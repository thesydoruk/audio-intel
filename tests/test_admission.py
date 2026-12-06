"""The interactive lane's async admission: limits, order, and clients that leave."""

from __future__ import annotations

import asyncio
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.server.admission import Admission, ClientGone  # noqa: E402
from audio_intel.transcribe.service import ServiceBusyError  # noqa: E402


def run(coro):
    return asyncio.run(coro)


class AdmissionTests(unittest.TestCase):
    def test_reserve_counts_uploads_against_the_queue(self) -> None:
        adm = Admission(concurrent=1, queue_max=1)
        first, second = adm.reserve(), adm.reserve()
        with self.assertRaises(ServiceBusyError):
            adm.reserve()
        self.assertEqual(adm.snapshot()["uploading"], 2)
        first.release()
        first.release()  # idempotent
        third = adm.reserve()
        second.release()
        third.release()
        self.assertEqual(adm.held, 0)

    def test_runs_at_most_concurrent_and_keeps_order(self) -> None:
        async def main() -> tuple[int, list[int]]:
            adm = Admission(concurrent=2, queue_max=10)
            lock = threading.Lock()
            active = peak = 0
            order: list[int] = []
            release = threading.Event()

            def work(i: int) -> int:
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                    order.append(i)
                release.wait(5)
                with lock:
                    active -= 1
                return i

            tickets = [adm.reserve() for _ in range(6)]
            tasks = []
            for i, ticket in enumerate(tickets):
                tasks.append(asyncio.ensure_future(ticket.run(lambda i=i: work(i))))
                await asyncio.sleep(0)
            for _ in range(200):
                await asyncio.sleep(0.01)
                if adm.in_flight == 2 and adm.queued == 4:
                    break
            self.assertEqual((adm.in_flight, adm.queued, adm.uploading), (2, 4, 0))
            release.set()
            results = await asyncio.gather(*tasks)
            self.assertEqual(results, list(range(6)))
            self.assertEqual(adm.held, 0)
            return peak, order

        peak, order = run(main())
        self.assertEqual(peak, 2)
        self.assertEqual(sorted(order[:2]), [0, 1])
        self.assertEqual(sorted(order), list(range(6)))

    def test_waiters_get_the_slot_in_arrival_order(self) -> None:
        async def main() -> list[int]:
            adm = Admission(concurrent=1, queue_max=10)
            order: list[int] = []
            release = threading.Event()

            def work(i: int) -> None:
                order.append(i)
                if i == 0:
                    release.wait(5)

            tasks = []
            for i in range(5):
                ticket = adm.reserve()
                tasks.append(asyncio.ensure_future(ticket.run(lambda i=i: work(i))))
                await asyncio.sleep(0.01)
            release.set()
            await asyncio.gather(*tasks)
            return order

        self.assertEqual(run(main()), [0, 1, 2, 3, 4])

    def test_client_that_leaves_while_queued_never_runs(self) -> None:
        async def main() -> list[str]:
            adm = Admission(concurrent=1, queue_max=4)
            ran: list[str] = []
            release = threading.Event()
            gone = asyncio.Event()

            async def disconnected() -> None:
                await gone.wait()

            def work(name: str) -> str:
                ran.append(name)
                if name == "first":
                    release.wait(5)
                return name

            first = asyncio.ensure_future(adm.reserve().run(lambda: work("first")))
            await asyncio.sleep(0.05)
            waiting = asyncio.ensure_future(
                adm.reserve().run(lambda: work("second"), disconnected=disconnected)
            )
            await asyncio.sleep(0.05)
            self.assertEqual(adm.queued, 1)
            gone.set()
            with self.assertRaises(ClientGone):
                await waiting
            self.assertEqual(adm.queued, 0)
            release.set()
            self.assertEqual(await first, "first")
            # The slot the leaver would have taken is free for the next one.
            self.assertEqual(await adm.reserve().run(lambda: work("third")), "third")
            self.assertEqual(adm.held, 0)
            return ran

        self.assertEqual(run(main()), ["first", "third"])

    def test_a_failing_run_gives_its_slot_back(self) -> None:
        async def main() -> None:
            adm = Admission(concurrent=1, queue_max=0)

            def boom() -> None:
                raise ValueError("decode failed")

            with self.assertRaises(ValueError):
                await adm.reserve().run(boom)
            self.assertEqual(adm.held, 0)
            self.assertEqual(await adm.reserve().run(lambda: 7), 7)

        run(main())


if __name__ == "__main__":
    unittest.main()
