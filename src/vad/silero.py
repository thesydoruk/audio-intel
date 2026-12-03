"""Silero VAD: detect speech regions before Whisper chunking.

Runs independently from faster-whisper's built-in VAD. Output is a list of
:class:`SpeechRegion` time spans used by :class:`~audio_intel.vad.pipeline.VadPipeline`
to build bounded decode chunks.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from audio_intel.common.model_pool import ModelPool
from audio_intel.config import VADConfig
from audio_intel.vad.regions import SpeechRegion
from audio_intel.vad.streaming import (
    SILERO_WINDOW_SAMPLES,
    SpeechEventTracker,
    filter_min_speech_duration,
    iter_onnx_speech_probs,
    iter_vad_windows,
    regions_from_vad_iterator_events,
    silero_onnx_session,
    total_samples_from_duration,
)

log = logging.getLogger("audio-intel")


class SileroVAD:
    """Speech activity detection using Silero VAD (independent from Whisper).

    Silero is stateful per stream, so the pool hands each request its own copy
    (a few MB each) instead of serializing every request behind one model.
    """

    def __init__(self, config: VADConfig) -> None:
        self.config = config
        self._pool: ModelPool[object] = ModelPool(self._create_model)

    def _create_model(self) -> object:
        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise ImportError(
                "silero-vad is required for speech detection. Install with: pip install silero-vad"
            ) from exc

        log.info("Loading Silero VAD model (onnx=%s)", self.config.use_onnx)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module=r"silero_vad|torchaudio")
            model = load_silero_vad(onnx=self.config.use_onnx)
        log.info("Silero VAD model loaded")
        return model

    def ensure_ready(self, num_workers: int = 1) -> None:
        """Load ``num_workers`` Silero VAD copies into memory."""
        self._pool.ensure_ready(num_workers)

    def detect(
        self,
        audio_path: str | Path,
        *,
        duration_s: float | None = None,
    ) -> list[SpeechRegion]:
        """Run Silero VAD on ``audio_path`` using streaming disk reads."""
        path = str(audio_path)
        if duration_s is None:
            from audio_intel.audio.decode import probe_media_duration

            duration_s = probe_media_duration(path)
        return self.detect_stream(path, duration_s)

    def _run_vad_iterator(
        self, model: object, windows: Iterator[np.ndarray], events: list[dict[str, float]]
    ) -> tuple[bool, int]:
        """The stock path: ``silero_vad.VADIterator`` over torch tensors."""
        try:
            from silero_vad import VADIterator
        except ImportError as exc:
            raise ImportError(
                "silero-vad is required for speech detection. Install with: pip install silero-vad"
            ) from exc

        iterator = VADIterator(
            model,
            threshold=self.config.threshold,
            sampling_rate=self.config.sample_rate,
            min_silence_duration_ms=self.config.min_silence_duration_ms,
            speech_pad_ms=self.config.speech_pad_ms,
        )
        window_count = 0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module=r"silero_vad|torchaudio")
            for window in windows:
                window_count += 1
                event = iterator(window, return_seconds=True, time_resolution=3)
                if event is not None:
                    events.append(event)
        return bool(iterator.triggered), window_count

    def detect_stream(self, audio_path: str, duration_s: float) -> list[SpeechRegion]:
        """Stream ``audio_path`` in blocks through Silero and collect speech regions.

        The ONNX model is driven directly (see :func:`iter_onnx_speech_probs`); a model
        without such a session goes through ``silero_vad.VADIterator``.
        """
        if self._pool.size == 0:
            raise RuntimeError("Silero VAD is not loaded; call ensure_ready() at startup")

        sample_rate = self.config.sample_rate
        total_samples = total_samples_from_duration(duration_s, sample_rate)
        windows = iter_vad_windows(
            audio_path,
            sample_rate=sample_rate,
            total_samples=total_samples,
            window_samples=SILERO_WINDOW_SAMPLES,
            block_duration_s=self.config.stream_block_s,
        )
        events: list[dict[str, float]] = []
        window_count = 0
        model = self._pool.acquire()
        try:
            session = silero_onnx_session(model) if sample_rate == 16000 else None
            if session is not None:
                tracker = SpeechEventTracker(
                    threshold=self.config.threshold,
                    sample_rate=sample_rate,
                    min_silence_duration_ms=self.config.min_silence_duration_ms,
                    speech_pad_ms=self.config.speech_pad_ms,
                )
                for prob in iter_onnx_speech_probs(session, windows, sample_rate=sample_rate):
                    window_count += 1
                    event = tracker.step(prob, SILERO_WINDOW_SAMPLES)
                    if event is not None:
                        events.append(event)
                speech_active_at_end = tracker.triggered
            else:
                speech_active_at_end, window_count = self._run_vad_iterator(model, windows, events)
        finally:
            self._pool.release(model)

        regions = regions_from_vad_iterator_events(
            events,
            duration_s=duration_s,
            speech_active_at_end=speech_active_at_end,
        )
        regions = filter_min_speech_duration(
            regions,
            min_speech_duration_ms=self.config.min_speech_duration_ms,
        )
        log.info(
            "VAD streaming finished: %.1fs audio, %d windows (%ds blocks), %d speech regions",
            duration_s,
            window_count,
            int(self.config.stream_block_s),
            len(regions),
        )
        return regions
