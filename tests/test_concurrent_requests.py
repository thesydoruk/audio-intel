"""Tests for parallel HTTP request limiting."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.config import load_config
from audio_intel.transcribe.service import (  # noqa: E402
    MAX_DECODE_WORKERS,
    ServiceBusyError,
    Transcriber,
    decode_worker_count,
)


class ConcurrentRequestsTest(unittest.TestCase):
    def test_whisper_pool_sized_for_concurrent_requests(self) -> None:
        cfg = replace(
            load_config(),
            whisper_parallel_workers=2,
            max_concurrent_requests=3,
            gpu_parallel=0,
            aed_enabled=False,
        )

        with (
            mock.patch("audio_intel.transcribe.service.WhisperEngine") as engine_cls,
            mock.patch("audio_intel.transcribe.service.VadPipeline") as vad_cls,
        ):
            vad = mock.MagicMock()
            vad_cls.from_server.return_value = vad
            Transcriber(cfg)

        engine_cls.return_value.ensure_workers.assert_called_once_with(6)
        vad.ensure_ready.assert_called_once()

    def test_decode_workers_follow_gpu_tokens(self) -> None:
        base = replace(load_config(), whisper_parallel_workers=1, max_concurrent_requests=16)
        # A decode holds a GPU token, so workers beyond the tokens would never run together.
        self.assertEqual(decode_worker_count(replace(base, gpu_parallel=2)), 2)
        self.assertEqual(decode_worker_count(replace(base, gpu_parallel=6)), 6)
        # Without a token limit the card's own limit applies.
        self.assertEqual(decode_worker_count(replace(base, gpu_parallel=0)), MAX_DECODE_WORKERS)
        self.assertEqual(
            decode_worker_count(replace(base, max_concurrent_requests=1, gpu_parallel=4)), 1
        )

    def test_health_reports_shared_model_calls(self) -> None:
        cfg = replace(load_config(), aed_enabled=False)
        counts = {"batches": 3, "items": 7, "queued": 0}

        with (
            mock.patch("audio_intel.transcribe.service.WhisperEngine") as engine_cls,
            mock.patch("audio_intel.transcribe.service.VadPipeline"),
        ):
            engine_cls.return_value.batching.return_value = counts
            transcriber = Transcriber(cfg)

        self.assertEqual(transcriber.snapshot()["batching"], {"whisper": counts})

    def test_semaphore_limits_active_runs(self) -> None:
        cfg = replace(load_config(), max_concurrent_requests=2, aed_enabled=False)

        with (
            mock.patch("audio_intel.transcribe.service.WhisperEngine"),
            mock.patch("audio_intel.transcribe.service.VadPipeline") as vad_cls,
        ):
            vad = mock.MagicMock()
            vad_cls.from_server.return_value = vad
            transcriber = Transcriber(cfg)

        gate = threading.Event()
        release = threading.Event()
        active = threading.Lock()
        active_count = 0
        peak_active = 0

        def slow_run(*args, **kwargs):
            nonlocal active_count, peak_active
            with active:
                active_count += 1
                peak_active = max(peak_active, active_count)
            gate.set()
            release.wait(timeout=5.0)
            with active:
                active_count -= 1
            return {"text": "", "languages": [], "confidence": 0.0, "duration": 0.0, "segments": []}

        with mock.patch.object(transcriber, "_run", side_effect=slow_run):
            threads = [
                threading.Thread(target=transcriber.transcribe, args=("a.wav",)) for _ in range(3)
            ]
            for thread in threads:
                thread.start()

            self.assertTrue(gate.wait(timeout=5.0), "expected two concurrent runs to start")
            with active:
                self.assertEqual(active_count, 2)
                self.assertEqual(peak_active, 2)

            release.set()
            for thread in threads:
                thread.join(timeout=5.0)
                self.assertFalse(thread.is_alive())

        self.assertEqual(peak_active, 2)

    def test_rejects_requests_beyond_the_queue_limit(self) -> None:
        cfg = replace(
            load_config(), max_concurrent_requests=1, max_queued_requests=1, aed_enabled=False
        )

        with (
            mock.patch("audio_intel.transcribe.service.WhisperEngine"),
            mock.patch("audio_intel.transcribe.service.VadPipeline") as vad_cls,
        ):
            vad_cls.from_server.return_value = mock.MagicMock()
            transcriber = Transcriber(cfg)

        started = threading.Event()
        release = threading.Event()

        def slow_run(*args, **kwargs):
            started.set()
            release.wait(5)
            return {"ok": True}

        with mock.patch.object(transcriber, "_run", side_effect=slow_run):
            running = threading.Thread(target=transcriber.transcribe, args=("a.wav",))
            running.start()
            self.assertTrue(started.wait(2))
            # One request may wait in line ...
            waiting = threading.Thread(target=transcriber.transcribe, args=("b.wav",))
            waiting.start()
            for _ in range(100):
                with transcriber._queue_lock:
                    if transcriber._queued == 1:
                        break
                time.sleep(0.01)
            # ... the next one is turned away at once instead of holding a thread.
            with self.assertRaises(ServiceBusyError):
                transcriber.transcribe("c.wav")
            release.set()
            running.join(2)
            waiting.join(2)

        with transcriber._queue_lock:
            self.assertEqual(transcriber._queued, 0)


if __name__ == "__main__":
    unittest.main()
