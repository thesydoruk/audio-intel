"""The interactive lane's admission: who runs now, who waits, who is turned away.

Waiting happens on the event loop, not in a worker thread. The old way parked
one server thread per queued request on a ``threading.Semaphore``, and those
threads come from the same pool that serves file downloads and form parsing,
so a long queue stalled everything else. Here a queued request is a coroutine
waiting on an :class:`asyncio.Semaphore`; only a request that holds a slot
takes a thread, from a limiter of its own sized ``MAX_CONCURRENT_REQUESTS``.

A place in line is claimed as a :class:`Ticket` as soon as the upload starts,
before the file is read, so a full lane answers ``503`` before the client has
sent the whole file, and parallel uploads cannot overshoot the queue limit.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

import anyio
import anyio.to_thread
from audio_intel.transcribe.service import ServiceBusyError

log = logging.getLogger("audio-intel")

T = TypeVar("T")


class ClientGone(Exception):
    """The client disconnected while its request was waiting for a slot."""


class Admission:
    """At most ``concurrent`` requests run; ``concurrent + queue_max`` may hold a place.

    Every method runs on the event loop (one thread), so plain counters suffice.
    """

    def __init__(self, *, concurrent: int, queue_max: int) -> None:
        self.concurrent = max(1, int(concurrent))
        self.queue_max = max(0, int(queue_max))
        self._slots: asyncio.Semaphore | None = None
        self._limiter: anyio.CapacityLimiter | None = None
        self.uploading = 0
        self.queued = 0
        self.in_flight = 0

    @property
    def capacity(self) -> int:
        return self.concurrent + self.queue_max

    @property
    def held(self) -> int:
        return self.uploading + self.queued + self.in_flight

    def has_room(self) -> bool:
        return self.held < self.capacity

    def reserve(self) -> Ticket:
        """Claim a place in line or raise :class:`ServiceBusyError` at once."""
        if not self.has_room():
            raise ServiceBusyError(
                f"{self.held - min(self.in_flight, self.concurrent)} request(s) already waiting "
                f"(MAX_QUEUED_REQUESTS={self.queue_max})"
            )
        self.uploading += 1
        return Ticket(self)

    def snapshot(self) -> dict:
        return {
            "in_flight": self.in_flight,
            "queued": self.queued,
            "uploading": self.uploading,
            "max": self.concurrent,
            "queue_max": self.queue_max,
        }

    def _primitives(self) -> tuple[asyncio.Semaphore, anyio.CapacityLimiter]:
        # Built on first use: both bind to the running event loop.
        if self._slots is None or self._limiter is None:
            self._slots = asyncio.Semaphore(self.concurrent)
            self._limiter = anyio.CapacityLimiter(self.concurrent)
        return self._slots, self._limiter


class Ticket:
    """One request's place in line: uploading → queued → in flight → released."""

    def __init__(self, admission: Admission) -> None:
        self._admission = admission
        self._state = "uploading"

    def release(self) -> None:
        """Give the place back (idempotent); used when a request ends before it runs."""
        adm = self._admission
        if self._state == "uploading":
            adm.uploading -= 1
        elif self._state == "queued":
            adm.queued -= 1
        self._state = "released"

    async def run(
        self,
        fn: Callable[[], T],
        *,
        disconnected: Callable[[], Awaitable[None]] | None = None,
    ) -> T:
        """Wait for a slot (giving up if the client leaves), then run ``fn`` in a thread.

        Raises :class:`ClientGone` when ``disconnected`` finishes first.
        """
        adm = self._admission
        if self._state != "uploading":
            raise RuntimeError(f"ticket already {self._state}")
        slots, limiter = adm._primitives()
        adm.uploading -= 1
        adm.queued += 1
        self._state = "queued"
        try:
            await _acquire_unless(slots, disconnected)
        except BaseException:
            self.release()
            raise
        adm.queued -= 1
        adm.in_flight += 1
        self._state = "running"
        try:
            return await anyio.to_thread.run_sync(fn, limiter=limiter)
        finally:
            adm.in_flight -= 1
            self._state = "released"
            slots.release()


async def _acquire_unless(
    slots: asyncio.Semaphore, disconnected: Callable[[], Awaitable[None]] | None
) -> None:
    """Acquire ``slots``; raise :class:`ClientGone` if ``disconnected`` returns first."""
    if disconnected is None or not slots.locked():
        await slots.acquire()
        return
    acquire = asyncio.ensure_future(slots.acquire())
    gone = asyncio.ensure_future(disconnected())
    try:
        await asyncio.wait({acquire, gone}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        gone.cancel()
        if acquire.done() and not acquire.cancelled():
            slots.release()
        else:
            acquire.cancel()
        raise
    if not gone.done():
        gone.cancel()
        return  # the slot came first
    if acquire.done() and not acquire.cancelled():
        # Both finished in the same tick: the slot is ours but nobody is listening.
        slots.release()
    else:
        acquire.cancel()
    raise ClientGone()
