"""Unit tests for the BEATs sound-event detector without torch or the checkpoint.

The model is replaced by a function of the padded windows, so window planning, the
padding of short takes, smoothing, trimming at seams and the checkpoint key layout are
checked on plain arrays.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.config import load_config  # noqa: E402
from audio_intel.events.beats.classes import STRONG_CLASSES  # noqa: E402
from audio_intel.events.detector import (  # noqa: E402
    FRAMES_PER_WINDOW,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    AedParams,
    AudioEventDetector,
    pad_window,
    remap_checkpoint_keys,
    resolve_checkpoint,
    window_frames,
)
from audio_intel.events.framewise import plan_aed_windows, smooth_framewise  # noqa: E402

LAUGH = STRONG_CLASSES.index("Laughter")
COUGH = STRONG_CLASSES.index("Cough")


class StrongClassesTest(unittest.TestCase):
    def test_447_distinct_classes_with_the_human_sounds(self) -> None:
        self.assertEqual(len(STRONG_CLASSES), 447)
        self.assertEqual(len(set(STRONG_CLASSES)), 447)
        for name in ("Laughter", "Chuckle, chortle", "Cough", "Sigh", "Crying, sobbing"):
            self.assertIn(name, STRONG_CLASSES)


class CheckpointKeysTest(unittest.TestCase):
    def test_backbone_and_strong_head_kept_weak_head_dropped(self) -> None:
        state = {
            "model.model.encoder.layers.0.fc1.weight": 1,
            "model.model.patch_embedding.weight": 2,
            "strong_head.weight": 3,
            "strong_head.bias": 4,
            "weak_head.weight": 5,
            "weak_head.bias": 6,
        }
        self.assertEqual(
            remap_checkpoint_keys(state),
            {
                "beats.encoder.layers.0.fc1.weight": 1,
                "beats.patch_embedding.weight": 2,
                "strong_head.weight": 3,
                "strong_head.bias": 4,
            },
        )

    def test_unknown_key_is_an_error(self) -> None:
        with self.assertRaises(KeyError):
            remap_checkpoint_keys({"seq_model.rnn.weight": 0})

    def test_configured_checkpoint_must_exist(self) -> None:
        cfg = replace(load_config(), aed_checkpoint="/nowhere/BEATs_strong_1.pt")
        with self.assertRaises(FileNotFoundError):
            resolve_checkpoint(cfg)


class WindowShapeTest(unittest.TestCase):
    def test_short_take_padded_to_ten_seconds(self) -> None:
        take = np.ones(int(1.5 * SAMPLE_RATE), dtype=np.float32)
        padded = pad_window(take)
        self.assertEqual(padded.shape, (WINDOW_SAMPLES,))
        self.assertEqual(float(padded[: take.shape[0]].min()), 1.0)
        self.assertEqual(float(padded[take.shape[0] :].max()), 0.0)

    def test_frames_cover_only_real_audio(self) -> None:
        self.assertEqual(window_frames(int(1.5 * SAMPLE_RATE)), 38)  # ceil(1.5 / 0.04)
        self.assertEqual(window_frames(WINDOW_SAMPLES), FRAMES_PER_WINDOW)
        self.assertEqual(window_frames(1), 1)

    def test_windows_never_exceed_ten_seconds(self) -> None:
        jobs = plan_aed_windows(
            int(25.2 * SAMPLE_RATE),
            window_samples=WINDOW_SAMPLES,
            overlap_samples=SAMPLE_RATE,
            min_tail_samples=0,
        )
        self.assertEqual(len(jobs), 3)
        self.assertTrue(all(job.end - job.start <= WINDOW_SAMPLES for job in jobs))
        self.assertEqual(jobs[-1].end, int(25.2 * SAMPLE_RATE))


class SmoothingTest(unittest.TestCase):
    def test_single_frame_spike_flattened(self) -> None:
        probs = np.zeros((20, 2), dtype=np.float32)
        probs[10, 0] = 1.0
        smoothed = smooth_framewise(probs, 5)
        self.assertAlmostEqual(float(smoothed[:, 0].max()), 0.2, places=5)
        self.assertEqual(float(smoothed[:, 1].max()), 0.0)

    def test_run_of_frames_survives(self) -> None:
        probs = np.zeros((20, 1), dtype=np.float32)
        probs[5:12, 0] = 0.8
        self.assertAlmostEqual(float(smooth_framewise(probs, 5)[8, 0]), 0.8, places=5)

    def test_one_frame_means_no_smoothing(self) -> None:
        probs = np.random.default_rng(0).random((10, 3)).astype(np.float32)
        np.testing.assert_array_equal(smooth_framewise(probs, 1), probs)


def _detector(**overrides) -> AudioEventDetector:
    cfg = replace(load_config(), aed_overlap_s=1.0, aed_batch_windows=2, **overrides)
    return AudioEventDetector(cfg)


def _params(**overrides) -> AedParams:
    base = AedParams(
        min_score=0.3,
        top_k=3,
        merge_gap_s=0.2,
        min_duration_s=0.1,
        exclude_speech=True,
        smooth_s=0.2,
    )
    return replace(base, **overrides)


def _audio_with_laugh(seconds: float, laugh_from: float, laugh_to: float) -> np.ndarray:
    """A waveform whose value marks the laugh (the fake model reads it back)."""
    audio = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
    audio[int(laugh_from * SAMPLE_RATE) : int(laugh_to * SAMPLE_RATE)] = 1.0
    return audio


def _fake_model(windows: list[np.ndarray]) -> np.ndarray:
    """Laughter probability 0.9 on every 40 ms frame whose audio is marked."""
    out = np.zeros((len(windows), FRAMES_PER_WINDOW, len(STRONG_CLASSES)), dtype=np.float32)
    frame = WINDOW_SAMPLES // FRAMES_PER_WINDOW
    for i, window in enumerate(windows):
        marked = window.reshape(FRAMES_PER_WINDOW, frame).max(axis=1) > 0.5
        out[i, marked, LAUGH] = 0.9
    return out


def _run(detector: AudioEventDetector, audio: np.ndarray, params: AedParams, debug_top_n=0):
    def load_window(path, rate, start_s, duration_s):
        start = int(round(start_s * rate))
        return audio[start : start + int(round(duration_s * rate))]

    calls: list[int] = []

    def infer(model, windows):
        calls.append(len(windows))
        return _fake_model(windows)

    with (
        mock.patch("audio_intel.audio.decode.load_audio_window", side_effect=load_window),
        mock.patch.object(detector._pool, "acquire", return_value=object()),
        mock.patch.object(detector._pool, "release"),
        mock.patch.object(detector, "_infer_windows", side_effect=infer),
    ):
        events, debug = detector.detect_file(
            "take.wav",
            params=params,
            debug_top_n=debug_top_n,
            duration_s=audio.shape[0] / SAMPLE_RATE,
        )
    return events, debug, calls


class DetectFileTest(unittest.TestCase):
    def test_chuckle_in_a_short_take(self) -> None:
        audio = _audio_with_laugh(2.4, 1.0, 1.32)
        events, debug, calls = _run(_detector(), audio, _params(), debug_top_n=3)
        self.assertEqual(calls, [1])
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(
            (event["kind"], event["label"], event["index"]), ("sound", "Laughter", LAUGH)
        )
        self.assertAlmostEqual(event["start"], 1.0, delta=0.08)
        self.assertAlmostEqual(event["end"], 1.32, delta=0.08)
        self.assertAlmostEqual(event["score"], 0.9, places=3)
        self.assertEqual(debug[0]["label"], "Laughter")
        self.assertAlmostEqual(debug[0]["at"], 1.16, delta=0.08)

    def test_short_noise_below_min_duration_dropped(self) -> None:
        audio = _audio_with_laugh(3.0, 1.0, 1.04)  # one frame: smoothed to 0.18
        events, _debug, _calls = _run(_detector(), audio, _params())
        self.assertEqual(events, [])

    def test_laugh_across_a_window_seam_is_one_event(self) -> None:
        audio = _audio_with_laugh(25.0, 9.0, 10.6)
        events, _debug, calls = _run(_detector(), audio, _params())
        self.assertEqual(calls, [2, 1])  # three windows, batches of two
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["start"], 9.0, delta=0.08)
        self.assertAlmostEqual(events[0]["end"], 10.6, delta=0.08)

    def test_late_laugh_in_the_padded_last_window(self) -> None:
        audio = _audio_with_laugh(21.5, 20.5, 21.0)
        events, _debug, _calls = _run(_detector(), audio, _params())
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["start"], 20.5, delta=0.08)
        self.assertLessEqual(events[0]["end"], 21.5)

    def test_overrides_reach_the_thresholds(self) -> None:
        audio = _audio_with_laugh(3.0, 1.0, 1.4)
        events, _debug, _calls = _run(_detector(), audio, _params(min_score=0.95))
        self.assertEqual(events, [])

    def test_params_from_config_and_request(self) -> None:
        cfg = replace(load_config(), aed_smooth_s=0.2, aed_min_score=0.3)
        params = AedParams.from_config(cfg).with_overrides({"smooth_s": 0.0, "min_score": None})
        self.assertEqual(params.smooth_frames, 1)
        self.assertEqual(params.min_score, 0.3)
        self.assertEqual(AedParams.from_config(cfg).smooth_frames, 5)


if __name__ == "__main__":
    unittest.main()
