"""Tests for the Whisper engine sharing one set of weights across decode workers."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.transcribe.engine import (  # noqa: E402
    ClipTranscription,
    WhisperEngine,
    WhisperRuntime,
)


def _runtime() -> WhisperRuntime:
    return WhisperRuntime(model="large-v3-turbo", device="cpu", compute_type="int8")


class WhisperEngineTest(unittest.TestCase):
    def test_workers_share_one_model(self) -> None:
        with mock.patch("audio_intel.transcribe.engine.WhisperModel") as model_cls:
            engine = WhisperEngine(_runtime())
            engine.ensure_workers(4)
            engine.ensure_workers(4)
            engine.ensure_workers(2)

        model_cls.assert_called_once()
        self.assertEqual(model_cls.call_args.kwargs["num_workers"], 4)
        self.assertEqual(engine.workers, 4)

    def test_growing_reloads_with_the_larger_worker_count(self) -> None:
        with mock.patch("audio_intel.transcribe.engine.WhisperModel") as model_cls:
            engine = WhisperEngine(_runtime())
            engine.ensure_workers(1)
            engine.ensure_workers(3)

        self.assertEqual([call.kwargs["num_workers"] for call in model_cls.call_args_list], [1, 3])
        self.assertEqual(engine.workers, 3)

    def test_parallel_decodes_are_capped_at_the_worker_count(self) -> None:
        engine = WhisperEngine(_runtime())
        with mock.patch("audio_intel.transcribe.engine.WhisperModel"):
            engine.ensure_workers(2)

        lock = threading.Lock()
        release = threading.Event()
        active = 0
        peak = 0
        started = threading.Semaphore(0)

        def fake_decode(model, clip, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            started.release()
            release.wait(2)
            with lock:
                active -= 1
            return ClipTranscription(segments=[], language="en", language_probability=1.0)

        with mock.patch.object(engine, "_decode", side_effect=fake_decode):
            threads = [
                threading.Thread(
                    target=engine.transcribe_array, args=(None,), kwargs={"language": None}
                )
                for _ in range(3)
            ]
            for thread in threads:
                thread.start()
            self.assertTrue(started.acquire(timeout=2))
            self.assertTrue(started.acquire(timeout=2))
            # The third caller waits for a free worker.
            self.assertFalse(started.acquire(timeout=0.2))
            release.set()
            for thread in threads:
                thread.join(2)

        self.assertEqual(peak, 2)

    def test_first_decode_loads_a_single_worker(self) -> None:
        engine = WhisperEngine(_runtime())
        with (
            mock.patch("audio_intel.transcribe.engine.WhisperModel") as model_cls,
            mock.patch.object(
                engine,
                "_decode",
                return_value=ClipTranscription(
                    segments=[], language="en", language_probability=1.0
                ),
            ),
        ):
            engine.transcribe_array(None, language=None)

        self.assertEqual(model_cls.call_args.kwargs["num_workers"], 1)


if __name__ == "__main__":
    unittest.main()
