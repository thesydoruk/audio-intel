"""Tests for the Whisper engine sharing one set of weights across decode workers."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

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


class _FakeCt2:
    """Counts calls like the CTranslate2 Whisper model would receive them."""

    device = "cpu"
    device_index = [0]
    is_multilingual = True

    def __init__(self) -> None:
        self.encoded: list[tuple] = []
        self.generated: list[tuple[int, dict]] = []
        self.first_running = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def encode(self, features, to_cpu=False):
        shape = tuple(np.asarray(features).shape)
        self.encoded.append(shape)
        return ("encoded", shape[0])

    def generate(self, encoder_output, prompts, **options):
        self.generated.append((len(prompts), options))
        self.first_running.set()
        self.release.wait(timeout=5)
        return [("result", tuple(prompt)) for prompt in prompts]

    def detect_language(self, encoder_output):
        return [[("<|en|>", 1.0)]]


def _engine_with(ct2: _FakeCt2, *, batch_windows: int, workers: int = 1) -> WhisperEngine:
    runtime = WhisperRuntime(
        model="large-v3-turbo", device="cpu", compute_type="int8", batch_windows=batch_windows
    )
    engine = WhisperEngine(runtime)
    with mock.patch("audio_intel.transcribe.engine.WhisperModel") as model_cls:
        model_cls.return_value.model = ct2
        engine.ensure_workers(workers)
    return engine


def _window() -> np.ndarray:
    return np.zeros((1, 4, 30), dtype=np.float32)


class SharedDecodeTest(unittest.TestCase):
    """Windows of concurrent requests share one encode and one generate call."""

    def _decode_one(self, engine: WhisperEngine, prompt: list[int], out: dict, **options) -> None:
        def fake_decode(model, clip, **kwargs):
            encoded = model.model.encode(_window())
            out[prompt[0]] = model.model.generate(encoded, [prompt], beam_size=5, **options)
            return ClipTranscription(segments=[], language="en", language_probability=1.0)

        with mock.patch.object(engine, "_decode", side_effect=fake_decode):
            engine.transcribe_array(None, language="en", word_timestamps=False)

    def test_one_at_a_time_when_sharing_is_off(self) -> None:
        ct2 = _FakeCt2()
        engine = _engine_with(ct2, batch_windows=1)
        out: dict = {}
        self._decode_one(engine, [7], out)

        self.assertEqual(ct2.encoded, [(1, 4, 30)])
        self.assertEqual(out[7], [("result", (7,))])
        self.assertEqual(engine.batching()["batches"], 0)

    def test_waiting_windows_are_decoded_in_one_call(self) -> None:
        ct2 = _FakeCt2()
        engine = _engine_with(ct2, batch_windows=8)
        out: dict = {}
        ct2.release.clear()
        first = threading.Thread(target=self._decode_one, args=(engine, [1], out))
        first.start()
        self.assertTrue(ct2.first_running.wait(timeout=5))
        others = [
            threading.Thread(target=self._decode_one, args=(engine, [n], out)) for n in (2, 3, 4)
        ]
        for thread in others:
            thread.start()
        for _ in range(500):
            if engine.batching()["queued"] == 3:
                break
            threading.Event().wait(0.01)
        ct2.release.set()
        for thread in [first, *others]:
            thread.join(timeout=5)

        self.assertEqual(ct2.encoded, [(1, 4, 30), (3, 4, 30)])
        self.assertEqual([count for count, _ in ct2.generated], [1, 3])
        self.assertEqual(out, {n: [("result", (n,))] for n in (1, 2, 3, 4)})

    def test_windows_with_other_decode_options_get_a_call_of_their_own(self) -> None:
        ct2 = _FakeCt2()
        engine = _engine_with(ct2, batch_windows=8)
        out: dict = {}
        ct2.release.clear()
        first = threading.Thread(target=self._decode_one, args=(engine, [1], out))
        first.start()
        self.assertTrue(ct2.first_running.wait(timeout=5))
        others = [
            threading.Thread(target=self._decode_one, args=(engine, [2], out)),
            threading.Thread(
                target=self._decode_one, args=(engine, [3], out), kwargs={"patience": 2}
            ),
        ]
        for thread in others:
            thread.start()
        for _ in range(500):
            if engine.batching()["queued"] == 2:
                break
            threading.Event().wait(0.01)
        ct2.release.set()
        for thread in [first, *others]:
            thread.join(timeout=5)

        self.assertEqual(sorted(count for count, _ in ct2.generated), [1, 1, 1])
        self.assertEqual(out[3], [("result", (3,))])

    def test_a_fallback_temperature_encodes_the_window_itself(self) -> None:
        ct2 = _FakeCt2()
        engine = _engine_with(ct2, batch_windows=8)
        seen: list = []

        def fake_decode(model, clip, **kwargs):
            encoded = model.model.encode(_window())
            model.model.generate(encoded, [[1]], beam_size=5)
            seen.append(model.model.generate(encoded, [[1]], beam_size=1, sampling_temperature=0.2))
            model.model.generate(encoded, [[1]], beam_size=1, sampling_temperature=0.4)
            return ClipTranscription(segments=[], language="en", language_probability=1.0)

        with mock.patch.object(engine, "_decode", side_effect=fake_decode):
            engine.transcribe_array(None, language="en", word_timestamps=False)

        # One shared encode for the first pass, one of the window's own for the fallbacks.
        self.assertEqual(len(ct2.encoded), 2)
        self.assertEqual([count for count, _ in ct2.generated], [1, 1, 1])
        self.assertEqual(ct2.generated[1][1]["sampling_temperature"], 0.2)
        self.assertEqual(seen, [[("result", (1,))]])

    def test_whisper_word_timestamps_keep_the_window_to_itself(self) -> None:
        ct2 = _FakeCt2()
        engine = _engine_with(ct2, batch_windows=8)

        def fake_decode(model, clip, **kwargs):
            model.model.generate(model.model.encode(_window()), [[1]], beam_size=5)
            return ClipTranscription(segments=[], language="en", language_probability=1.0)

        with mock.patch.object(engine, "_decode", side_effect=fake_decode):
            engine.transcribe_array(None, language="en", word_timestamps=True)

        self.assertEqual(engine.batching()["batches"], 0)
        self.assertEqual(len(ct2.encoded), 1)

    def test_language_detection_never_holds_two_tokens(self) -> None:
        ct2 = _FakeCt2()
        engine = _engine_with(ct2, batch_windows=8)
        token = threading.Semaphore(1)
        refused: list[str] = []

        class OneToken:
            def __enter__(self) -> None:
                if not token.acquire(blocking=False):
                    refused.append("second token asked for while holding the only one")

            def __exit__(self, *exc: object) -> None:
                token.release()

        def fake_decode(model, clip, **kwargs):
            # Language detection needs the window's own encoder output first.
            model.model.detect_language(model.model.encode(_window()))
            return ClipTranscription(segments=[], language="en", language_probability=1.0)

        with mock.patch.object(engine, "_decode", side_effect=fake_decode):
            engine.transcribe_array(None, language=None, word_timestamps=False, gpu_guard=OneToken)

        self.assertEqual(refused, [])
        self.assertEqual(len(ct2.encoded), 1)

    def test_the_gpu_guard_wraps_calls_into_the_model(self) -> None:
        from contextlib import contextmanager

        ct2 = _FakeCt2()
        engine = _engine_with(ct2, batch_windows=8)
        held = 0
        seen: list[int] = []

        @contextmanager
        def guard():
            nonlocal held
            held += 1
            try:
                yield
            finally:
                held -= 1

        original = ct2.generate

        def generate(encoder_output, prompts, **options):
            seen.append(held)
            return original(encoder_output, prompts, **options)

        ct2.generate = generate  # type: ignore[method-assign]

        def fake_decode(model, clip, **kwargs):
            encoded = model.model.encode(_window())
            model.model.generate(encoded, [[1]], beam_size=5)
            model.model.generate(encoded, [[1]], beam_size=1, sampling_temperature=0.2)
            seen.append(held)
            return ClipTranscription(segments=[], language="en", language_probability=1.0)

        with mock.patch.object(engine, "_decode", side_effect=fake_decode):
            engine.transcribe_array(None, language="en", word_timestamps=False, gpu_guard=guard)

        # Held inside both generate calls, released around them.
        self.assertEqual(seen, [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
