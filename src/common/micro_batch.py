"""Run a model on batches gathered from concurrent callers.

A short request has one or two inputs for a model (one 10 s window for the sound-event
model, say). Run alone, each pays the model's fixed cost and needs a model copy of its
own to overlap with other requests. :class:`MicroBatcher` puts one worker thread in
front of a single copy: callers hand it their inputs and wait, and the worker runs
whatever has queued up while the previous batch was on the GPU as one batch. Nothing
waits on a timer, so a lone request runs at once and batches form only under load.

A caller with more inputs than ``max_batch`` is served over several batches, and the
inputs of other callers share those batches, so a long file does not hold short ones
back for longer than one batch.

With ``workers`` above one, that many batches run at the same time (a model that
serves several calls at once, such as a CTranslate2 model with several workers); a
batch then holds more than one item only when more callers wait than workers are free.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")

Guard = Callable[[], AbstractContextManager[Any]]


class _Request(Generic[T, R]):
    __slots__ = ("done", "error", "guard", "items", "results", "taken", "waiting")

    def __init__(self, items: Sequence[T], guard: Guard | None) -> None:
        self.items = items
        self.guard = guard
        self.results: list[R | None] = [None] * len(items)
        self.taken = 0  # items already handed to a batch
        self.waiting = len(items)  # items without a result yet
        self.error: BaseException | None = None
        self.done = threading.Event()


class MicroBatcher(Generic[T, R]):
    """Worker threads that run ``run(items)`` on up to ``max_batch`` queued items.

    ``run`` gets a list of items from one or several callers and returns one result per
    item, in order. It is only ever called from a worker thread, one batch per worker
    at a time.
    """

    def __init__(
        self,
        run: Callable[[list[T]], Sequence[R]],
        *,
        max_batch: int,
        name: str = "micro-batch",
        workers: int = 1,
    ) -> None:
        self._run = run
        self.max_batch = max(1, int(max_batch))
        self._name = name
        self._cond = threading.Condition()
        self._pending: deque[_Request[T, R]] = deque()
        self._workers = max(1, int(workers))
        self._threads: list[threading.Thread] = []
        self._closed = False
        self._batches = 0
        self._items = 0

    def ensure_workers(self, workers: int) -> None:
        """Grow to at least ``workers`` batches at a time (never shrinks)."""
        with self._cond:
            self._workers = max(self._workers, int(workers))
            if self._threads:
                self._start_threads()

    def _start_threads(self) -> None:
        while len(self._threads) < self._workers:
            thread = threading.Thread(
                target=self._work, name=f"{self._name}-{len(self._threads)}", daemon=True
            )
            self._threads.append(thread)
            thread.start()

    def submit(self, items: Sequence[T], *, guard: Guard | None = None) -> list[R]:
        """Results for ``items``, in order; blocks until all of them have run.

        ``guard`` is a context manager factory the worker enters around a batch this
        request leads (a GPU token, for one). An error in ``run`` is raised here, in
        every caller that had an item in the failed batch.
        """
        if not items:
            return []
        request: _Request[T, R] = _Request(items, guard)
        with self._cond:
            if self._closed:
                raise RuntimeError(f"{self._name} batcher is closed")
            self._start_threads()
            self._pending.append(request)
            self._cond.notify()
        request.done.wait()
        if request.error is not None:
            raise request.error
        return request.results  # type: ignore[return-value]

    def close(self) -> None:
        """Stop the workers once the queue is empty; later ``submit`` calls fail."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            threads = list(self._threads)
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=5)

    def snapshot(self) -> dict:
        with self._cond:
            return {"batches": self._batches, "items": self._items, "queued": len(self._pending)}

    def _next_batch(self) -> list[tuple[_Request[T, R], int]] | None:
        with self._cond:
            while not self._pending:
                if self._closed:
                    return None
                self._cond.wait()
            batch: list[tuple[_Request[T, R], int]] = []
            while self._pending and len(batch) < self.max_batch:
                request = self._pending[0]
                take = min(self.max_batch - len(batch), len(request.items) - request.taken)
                batch.extend((request, request.taken + offset) for offset in range(take))
                request.taken += take
                if request.taken >= len(request.items):
                    self._pending.popleft()
            if self._pending:
                self._cond.notify()  # more is queued: another worker can start on it
            self._batches += 1
            self._items += len(batch)
            return batch

    def _work(self) -> None:
        while True:
            batch = self._next_batch()
            if batch is None:
                return
            guard = batch[0][0].guard or nullcontext
            error: BaseException | None = None
            try:
                with guard():
                    results = self._run([request.items[index] for request, index in batch])
                if len(results) != len(batch):
                    raise RuntimeError(
                        f"{self._name}: {len(results)} results for a batch of {len(batch)}"
                    )
                for (request, index), result in zip(batch, results, strict=True):
                    request.results[index] = result
            except BaseException as exc:  # noqa: BLE001 — handed to the callers
                error = exc
            with self._cond:
                for request, _index in batch:
                    request.waiting -= 1
                    if error is not None and request.error is None:
                        request.error = error
                        # The rest of a failed request is not worth running.
                        if request in self._pending:
                            self._pending.remove(request)
                    if request.waiting == 0 or request.error is not None:
                        request.done.set()
