"""MicroBatcher: concurrent callers share one batch, results keep their order."""

from __future__ import annotations

import sys
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.common.micro_batch import MicroBatcher  # noqa: E402


class MicroBatcherTest(unittest.TestCase):
    def test_a_lone_request_runs_at_once(self) -> None:
        batches: list[list[int]] = []

        def run(items: list[int]) -> list[int]:
            batches.append(list(items))
            return [item * 2 for item in items]

        batcher: MicroBatcher[int, int] = MicroBatcher(run, max_batch=4)
        self.assertEqual(batcher.submit([1, 2]), [2, 4])
        self.assertEqual(batcher.submit([]), [])
        self.assertEqual(batches, [[1, 2]])
        batcher.close()

    def test_requests_that_queue_up_share_a_batch(self) -> None:
        first_running = threading.Event()
        release = threading.Event()
        batches: list[list[int]] = []

        def run(items: list[int]) -> list[int]:
            batches.append(list(items))
            if len(batches) == 1:
                first_running.set()
                release.wait(timeout=5)
            return [item + 100 for item in items]

        batcher: MicroBatcher[int, int] = MicroBatcher(run, max_batch=8)
        results: dict[int, list[int]] = {}

        def call(value: int) -> None:
            results[value] = batcher.submit([value])

        first = threading.Thread(target=call, args=(0,))
        first.start()
        self.assertTrue(first_running.wait(timeout=5))
        others = [threading.Thread(target=call, args=(value,)) for value in (1, 2, 3)]
        for thread in others:
            thread.start()
        # The three are queued behind the batch that is running.
        for _ in range(500):
            if batcher.snapshot()["queued"] == 3:
                break
            threading.Event().wait(0.01)
        release.set()
        for thread in [first, *others]:
            thread.join(timeout=5)

        self.assertEqual(batches[0], [0])
        self.assertEqual(sorted(batches[1]), [1, 2, 3])
        self.assertEqual(results, {value: [value + 100] for value in range(4)})
        self.assertEqual(batcher.snapshot()["batches"], 2)
        batcher.close()

    def test_a_request_larger_than_a_batch_is_split_in_order(self) -> None:
        sizes: list[int] = []

        def run(items: list[int]) -> list[int]:
            sizes.append(len(items))
            return [-item for item in items]

        batcher: MicroBatcher[int, int] = MicroBatcher(run, max_batch=3)
        self.assertEqual(batcher.submit(list(range(8))), [-item for item in range(8)])
        self.assertEqual(sizes, [3, 3, 2])
        batcher.close()

    def test_an_error_reaches_the_caller_and_the_worker_lives_on(self) -> None:
        def run(items: list[int]) -> list[int]:
            if 13 in items:
                raise ValueError("unlucky")
            return items

        batcher: MicroBatcher[int, int] = MicroBatcher(run, max_batch=2)
        with self.assertRaises(ValueError):
            batcher.submit([13, 1, 2, 3])
        self.assertEqual(batcher.submit([5]), [5])
        batcher.close()

    def test_a_wrong_number_of_results_is_an_error(self) -> None:
        batcher: MicroBatcher[int, int] = MicroBatcher(lambda items: items[:-1], max_batch=4)
        with self.assertRaises(RuntimeError):
            batcher.submit([1, 2])
        batcher.close()

    def test_the_guard_wraps_the_batch(self) -> None:
        trace: list[str] = []

        @contextmanager
        def guard():
            trace.append("enter")
            try:
                yield
            finally:
                trace.append("exit")

        def run(items: list[int]) -> list[int]:
            trace.append("run")
            return items

        batcher: MicroBatcher[int, int] = MicroBatcher(run, max_batch=4)
        batcher.submit([1], guard=guard)
        self.assertEqual(trace, ["enter", "run", "exit"])
        batcher.close()

    def test_closed_batcher_refuses_work(self) -> None:
        batcher: MicroBatcher[int, int] = MicroBatcher(lambda items: items, max_batch=4)
        batcher.close()
        with self.assertRaises(RuntimeError):
            batcher.submit([1])


if __name__ == "__main__":
    unittest.main()
