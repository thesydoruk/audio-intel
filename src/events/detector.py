"""Non-speech sound detection: BEATs fine-tuned on AudioSet strong labels.

The model (``BEATs_strong_1`` of PretrainedSED, 447 AudioSet classes) scores 10 s of
16 kHz audio at a time on 40 ms frames. It reads the same 16 kHz WAV as Whisper; the
probabilities are smoothed over ``smooth_s`` and turned into events on the request
timeline by :mod:`audio_intel.events.framewise`.

Longer audio is cut into 10 s windows that overlap by ``SOUND_EVENTS_OVERLAP_S``; a
shorter last window (or a short take) is padded with silence to 10 s, as the model was
trained, and the frames past its real end are dropped. One copy of the model serves
every request: a worker thread runs the windows that concurrent requests have queued as
one batch of up to ``SOUND_EVENTS_BATCH_WINDOWS`` (see
:mod:`audio_intel.common.micro_batch`), so many short takes share a forward pass.

The checkpoint is downloaded on first use from PretrainedSED's GitHub release into
``MODEL_CACHE_DIR/sound-events`` and checked against its SHA-256, unless
``SOUND_EVENTS_CHECKPOINT`` names a local file.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from audio_intel.common.micro_batch import MicroBatcher
from audio_intel.common.model_pool import ModelPool
from audio_intel.config import Config
from audio_intel.events.beats.classes import STRONG_CLASSES
from audio_intel.events.framewise import (
    AedWindowJob,
    events_from_framewise,
    merge_debug_peaks,
    merge_sound_events,
    peak_labels_from_framewise,
    plan_aed_windows,
    smooth_framewise,
    trim_window_framewise_probs,
)

log = logging.getLogger("audio-intel")

SAMPLE_RATE = 16000
WINDOW_S = 10.0
WINDOW_SAMPLES = int(WINDOW_S * SAMPLE_RATE)
FRAMES_PER_WINDOW = 250
FRAME_S = WINDOW_S / FRAMES_PER_WINDOW  # 40 ms
CHECKPOINT_NAME = "BEATs_strong_1.pt"
CHECKPOINT_URL = (
    "https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/" + CHECKPOINT_NAME
)
CHECKPOINT_SHA256 = "db13a79ae90a0cfd0f9911a6a1d8cdb89324322bee642dcfe32de022123b8b54"


@dataclass(frozen=True)
class AedParams:
    """Effective detection thresholds for a single ``detect`` call.

    Seeded from the server :class:`~audio_intel.config.Config` and optionally overridden per request
    (debug / tuning) without mutating the global configuration.
    """

    min_score: float
    top_k: int
    merge_gap_s: float
    min_duration_s: float
    exclude_speech: bool
    smooth_s: float

    @classmethod
    def from_config(cls, cfg: Config) -> AedParams:
        return cls(
            min_score=cfg.aed_min_score,
            top_k=cfg.aed_top_k,
            merge_gap_s=cfg.aed_merge_gap_s,
            min_duration_s=cfg.aed_min_duration_s,
            exclude_speech=cfg.aed_exclude_speech,
            smooth_s=cfg.aed_smooth_s,
        )

    def with_overrides(self, overrides: dict | None) -> AedParams:
        """Return a copy with any non-``None`` override fields applied."""
        if not overrides:
            return self
        changes = {k: v for k, v in overrides.items() if v is not None and hasattr(self, k)}
        return replace(self, **changes) if changes else self

    @property
    def smooth_frames(self) -> int:
        return max(1, int(round(self.smooth_s / FRAME_S)))


def remap_checkpoint_keys(state: Mapping[str, Any]) -> dict[str, Any]:
    """PretrainedSED's checkpoint keys → :class:`StrongBeats` keys.

    The backbone is stored under ``model.model.``; the strong head is used as is and the
    clip-level (weak) head, which the frame-wise model does not need, is dropped.
    """
    out: dict[str, Any] = {}
    for key, value in state.items():
        if key.startswith("model.model."):
            out["beats." + key[len("model.model.") :]] = value
        elif key.startswith("strong_head."):
            out[key] = value
        elif not key.startswith("weak_head."):
            raise KeyError(f"unexpected key in the sound-event checkpoint: {key}")
    return out


def window_frames(samples: int) -> int:
    """Frames of a window that cover real audio (the rest of the 10 s is padding)."""
    return max(1, min(FRAMES_PER_WINDOW, math.ceil(samples / SAMPLE_RATE / FRAME_S)))


def pad_window(segment: np.ndarray) -> np.ndarray:
    """A window as the model takes it: exactly 10 s, silence after a short one."""
    segment = np.asarray(segment, dtype=np.float32)[:WINDOW_SAMPLES]
    if segment.shape[0] == WINDOW_SAMPLES:
        return segment
    return np.pad(segment, (0, WINDOW_SAMPLES - segment.shape[0]))


def resolve_checkpoint(cfg: Config) -> str:
    """Local path of the checkpoint, downloading the published one when missing."""
    if cfg.aed_checkpoint:
        if not os.path.isfile(cfg.aed_checkpoint):
            raise FileNotFoundError(f"SOUND_EVENTS_CHECKPOINT not found: {cfg.aed_checkpoint}")
        return cfg.aed_checkpoint
    target = os.path.join(cfg.download_root, "sound-events", CHECKPOINT_NAME)
    if not os.path.isfile(target):
        from torch.hub import download_url_to_file

        os.makedirs(os.path.dirname(target), exist_ok=True)
        log.info("Downloading sound-event checkpoint %s", CHECKPOINT_URL)
        download_url_to_file(CHECKPOINT_URL, target, hash_prefix=CHECKPOINT_SHA256)
    return target


class AudioEventDetector:
    """Pre-loaded BEATs (AudioSet strong) sound-event detector."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._pool = ModelPool(self._create_model)
        self._batcher: MicroBatcher[np.ndarray, np.ndarray] = MicroBatcher(
            self._run_batch, max_batch=max(1, cfg.aed_batch_windows), name="sound-events"
        )
        self._labels: list[str] = list(STRONG_CLASSES)

    @property
    def labels(self) -> list[str]:
        return self._labels

    def ensure_ready(self) -> None:
        """Pre-load the model (one copy, shared by every request)."""
        log.info("Loading the BEATs sound-event model (device=%s)", self._device())
        self._pool.ensure_ready(1)

    def release(self) -> None:
        """Drop the model; the next use loads it again."""
        self._pool.clear()

    def batching(self) -> dict:
        """Batches and windows run so far, for ``/health``."""
        return self._batcher.snapshot()

    def _device(self) -> str:
        device = self.cfg.aed_device
        if device.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    return "cpu"
            except ImportError:
                return "cpu"
        return device

    def _create_model(self) -> object:
        from audio_intel.events.beats.network import load_strong_beats

        started = time.perf_counter()
        model = load_strong_beats(resolve_checkpoint(self.cfg), self._device())
        log.info(
            "BEATs sound-event model loaded in %.1fs (%d classes)",
            time.perf_counter() - started,
            len(self._labels),
        )
        return model

    def _run_batch(self, windows: list[np.ndarray]) -> list[np.ndarray]:
        """One forward pass for windows of one or several requests (batcher thread)."""
        model = self._pool.acquire()
        try:
            return list(self._infer_windows(model, windows))
        finally:
            self._pool.release(model)

    def _infer_windows(self, model: object, windows: list[np.ndarray]) -> np.ndarray:
        """``[windows, 250, classes]`` probabilities of padded 10 s windows."""
        import torch

        device = next(model.parameters()).device  # type: ignore[attr-defined]
        batch = torch.from_numpy(np.stack(windows)).to(device)
        return model(batch).float().cpu().numpy()  # type: ignore[operator]

    def detect_file(
        self,
        path: str,
        *,
        params: AedParams | None = None,
        debug_top_n: int = 0,
        duration_s: float | None = None,
        gpu_guard: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Sound events of a 16 kHz mono WAV (the request's prepared Whisper WAV).

        ``gpu_guard`` is entered around the forward pass of a batch this request leads
        (a GPU token); reading the audio and building events run outside it.
        """
        from audio_intel.audio.decode import load_audio_window

        p = params or AedParams.from_config(self.cfg)
        if duration_s is None:
            from audio_intel.audio.decode import probe_media_duration

            duration_s = probe_media_duration(path)
        started = time.perf_counter()
        total = int(round(duration_s * SAMPLE_RATE))
        overlap = min(max(int(self.cfg.aed_overlap_s * SAMPLE_RATE), 0), WINDOW_SAMPLES - 1)
        jobs = plan_aed_windows(
            total, window_samples=WINDOW_SAMPLES, overlap_samples=overlap, min_tail_samples=0
        )
        batch_size = max(1, self.cfg.aed_batch_windows)
        events: list[dict] = []
        peaks: list[dict[int, dict]] = []
        for at in range(0, len(jobs), batch_size):
            batch = jobs[at : at + batch_size]
            segments = [
                load_audio_window(
                    path, SAMPLE_RATE, job.start / SAMPLE_RATE, (job.end - job.start) / SAMPLE_RATE
                )
                for job in batch
            ]
            probs = self._batcher.submit([pad_window(s) for s in segments], guard=gpu_guard)
            for job, segment, window_probs in zip(batch, segments, probs):
                job_events, job_peaks = self._window_events(
                    window_probs,
                    job,
                    samples=int(segment.shape[0]),
                    params=p,
                    overlap=overlap,
                    collect_debug=debug_top_n > 0,
                )
                events.extend(job_events)
                peaks.append(job_peaks)

        merged = merge_sound_events(events, p.merge_gap_s)
        debug = sorted(
            merge_debug_peaks(peaks).values(), key=lambda row: (-row["score"], row["label"])
        )[:debug_top_n]
        log.info(
            "AED: %.1fs audio in %d window(s), %d events in %.1fs (min_score=%.2f, smooth=%.2fs)",
            duration_s,
            len(jobs),
            len(merged),
            time.perf_counter() - started,
            p.min_score,
            p.smooth_s,
        )
        return merged, debug

    def _window_events(
        self,
        probs: np.ndarray,
        job: AedWindowJob,
        *,
        samples: int,
        params: AedParams,
        overlap: int,
        collect_debug: bool,
    ) -> tuple[list[dict], dict[int, dict]]:
        """Events and per-class peaks of one window, on the request timeline."""
        probs = smooth_framewise(probs[: window_frames(samples)], params.smooth_frames)
        probs, segment_duration_s, offset_s = trim_window_framewise_probs(
            probs,
            samples,
            start_sample=job.start,
            end_sample=job.end,
            total_samples=job.total_samples,
            overlap_half_samples=overlap // 2,
            sample_rate=SAMPLE_RATE,
        )
        frames = probs.shape[0]
        frame_dt = segment_duration_s / frames if frames > 0 else 0.0
        events = events_from_framewise(
            probs,
            frame_dt,
            self._labels,
            min_score=params.min_score,
            top_k=params.top_k,
            merge_gap_s=params.merge_gap_s,
            min_duration_s=params.min_duration_s,
            exclude_speech=params.exclude_speech,
            prompt_allowlist=self.cfg.aed_prompt_allowlist,
        )
        events = [
            {
                **event,
                "start": round(event["start"] + offset_s, 3),
                "end": round(event["end"] + offset_s, 3),
            }
            for event in events
        ]
        peaks: dict[int, dict] = {}
        if collect_debug:
            for row in peak_labels_from_framewise(
                probs, frame_dt, self._labels, top_n=len(self._labels)
            ):
                peaks[int(row["index"])] = {**row, "at": round(row["at"] + offset_s, 3)}
        return events, peaks
