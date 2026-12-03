"""Unit tests for streaming Silero VAD helpers."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.vad.regions import SpeechRegion
from audio_intel.vad.streaming import (  # noqa: E402
    SILERO_CONTEXT_SAMPLES,
    SILERO_WINDOW_SAMPLES,
    SpeechEventTracker,
    filter_min_speech_duration,
    iter_onnx_speech_probs,
    iter_vad_windows,
    regions_from_vad_iterator_events,
    silero_onnx_session,
    total_samples_from_duration,
)


def _write_pcm_wav(path: str, samples: np.ndarray, sample_rate: int = 16000) -> None:
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        pcm = np.clip(samples, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        handle.writeframes(pcm.tobytes())


class StreamingVadHelpersTest(unittest.TestCase):
    def test_total_samples_from_duration(self) -> None:
        self.assertEqual(total_samples_from_duration(1.0, 16000), 16000)

    def test_filter_min_speech_duration(self) -> None:
        regions = [
            SpeechRegion(start=0.0, end=0.1),
            SpeechRegion(start=1.0, end=2.0),
        ]
        kept = filter_min_speech_duration(regions, min_speech_duration_ms=250)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0].start, 1.0)

    def test_regions_from_vad_iterator_events_closes_trailing_speech(self) -> None:
        regions = regions_from_vad_iterator_events(
            [{"start": 1.0}, {"end": 2.0}, {"start": 5.0}],
            duration_s=10.0,
            speech_active_at_end=True,
        )
        self.assertEqual(len(regions), 2)
        self.assertAlmostEqual(regions[0].end, 2.0)
        self.assertAlmostEqual(regions[1].start, 5.0)
        self.assertAlmostEqual(regions[1].end, 10.0)

    def test_iter_vad_windows_reads_without_full_decode(self) -> None:
        sample_rate = 16000
        total_samples = SILERO_WINDOW_SAMPLES * 10 + 100
        samples = np.random.default_rng(0).standard_normal(total_samples).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            _write_pcm_wav(wav_path, samples, sample_rate=sample_rate)
            windows = list(
                iter_vad_windows(
                    wav_path,
                    sample_rate=sample_rate,
                    total_samples=total_samples,
                    window_samples=SILERO_WINDOW_SAMPLES,
                    block_duration_s=0.05,
                )
            )
        finally:
            os.unlink(wav_path)

        self.assertEqual(len(windows), 11)
        self.assertEqual(windows[0].shape[0], SILERO_WINDOW_SAMPLES)
        self.assertEqual(windows[-1].shape[0], SILERO_WINDOW_SAMPLES)

    def test_iter_vad_windows_stops_when_decode_returns_empty(self) -> None:
        """Oversized total_samples must not spin when reads hit EOF."""
        sample_rate = 16000
        real_samples = SILERO_WINDOW_SAMPLES * 2
        samples = np.random.default_rng(1).standard_normal(real_samples).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            _write_pcm_wav(wav_path, samples, sample_rate=sample_rate)
            windows = list(
                iter_vad_windows(
                    wav_path,
                    sample_rate=sample_rate,
                    total_samples=real_samples + SILERO_WINDOW_SAMPLES * 50,
                    window_samples=SILERO_WINDOW_SAMPLES,
                    block_duration_s=0.05,
                )
            )
        finally:
            os.unlink(wav_path)

        self.assertGreaterEqual(len(windows), 2)
        self.assertLessEqual(len(windows), 4)


class _FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    """Stands in for the Silero ONNX session: echoes the frame's mean, counts the state."""

    def __init__(self, names: tuple[str, ...] = ("input", "state", "sr")) -> None:
        self._names = names
        self.frames: list[np.ndarray] = []
        self.states: list[float] = []

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput(name) for name in self._names]

    def run(self, _outputs, feeds):
        self.frames.append(feeds["input"].copy())
        self.states.append(float(feeds["state"][0, 0, 0]))
        prob = np.array([[feeds["input"][0, SILERO_CONTEXT_SAMPLES:].mean()]], dtype=np.float32)
        return prob, feeds["state"] + 1


class _Model:
    def __init__(self, session: object) -> None:
        self.session = session


class OnnxSpeechProbsTest(unittest.TestCase):
    def test_context_and_state_carry_over(self) -> None:
        session = _FakeSession()
        windows = [
            np.full(SILERO_WINDOW_SAMPLES, value, dtype=np.float32) for value in (0.25, 0.5, 0.75)
        ]
        probs = list(iter_onnx_speech_probs(session, windows, sample_rate=16000))

        self.assertEqual(probs, [0.25, 0.5, 0.75])
        self.assertEqual(session.states, [0.0, 1.0, 2.0])
        # The first frame starts from silence; later ones from the previous frame's tail.
        self.assertTrue(np.all(session.frames[0][0, :SILERO_CONTEXT_SAMPLES] == 0.0))
        self.assertTrue(np.all(session.frames[1][0, :SILERO_CONTEXT_SAMPLES] == 0.25))
        self.assertTrue(np.all(session.frames[2][0, :SILERO_CONTEXT_SAMPLES] == 0.5))
        self.assertEqual(
            session.frames[0].shape, (1, SILERO_CONTEXT_SAMPLES + SILERO_WINDOW_SAMPLES)
        )

    def test_only_a_session_with_the_known_inputs_is_driven_directly(self) -> None:
        session = _FakeSession()
        self.assertIs(silero_onnx_session(_Model(session)), session)
        self.assertIsNone(silero_onnx_session(_Model(_FakeSession(("input", "h", "c", "sr")))))
        self.assertIsNone(silero_onnx_session(object()))


class SpeechEventTrackerTest(unittest.TestCase):
    def _tracker(self) -> SpeechEventTracker:
        return SpeechEventTracker(
            threshold=0.5, sample_rate=16000, min_silence_duration_ms=400, speech_pad_ms=200
        )

    def test_start_and_end_follow_the_silero_iterator_rule(self) -> None:
        tracker = self._tracker()
        probs = [0.1, 0.9, 0.9] + [0.1] * 20
        events = [tracker.step(prob, SILERO_WINDOW_SAMPLES) for prob in probs]

        # Speech from frame 2 (sample 1024): the pad reaches back past the start.
        self.assertEqual(events[1], {"start": 0.0})
        # Quiet from frame 4 (sample 2048); 400 ms later (frame 17) the end is
        # 2048 + 3200 (pad) - 512 = 4736 samples.
        ends = [(index, event) for index, event in enumerate(events) if event and "end" in event]
        self.assertEqual(ends, [(16, {"end": 0.296})])
        self.assertFalse(tracker.triggered)

    def test_a_dip_shorter_than_the_silence_does_not_end_speech(self) -> None:
        tracker = self._tracker()
        probs = [0.9] + [0.1] * 5 + [0.9] + [0.1] * 5
        events = [tracker.step(prob, SILERO_WINDOW_SAMPLES) for prob in probs]
        self.assertEqual([event for event in events if event], [{"start": 0.0}])
        self.assertTrue(tracker.triggered)

    def test_between_the_two_thresholds_nothing_changes(self) -> None:
        tracker = self._tracker()
        tracker.step(0.9, SILERO_WINDOW_SAMPLES)
        # 0.4 is under the start threshold but not 0.15 under it.
        events = [tracker.step(0.4, SILERO_WINDOW_SAMPLES) for _ in range(40)]
        self.assertEqual([event for event in events if event], [])
        self.assertTrue(tracker.triggered)


if __name__ == "__main__":
    unittest.main()
