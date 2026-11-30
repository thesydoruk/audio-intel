"""Unified faster-whisper transcription for the HTTP service.

``WhisperEngine`` loads the weights once and runs parallel chunk workers on
CTranslate2's own workers (``num_workers``), which share those weights on the
device. Separate ``WhisperModel`` copies cost ~0.9 GB of VRAM each for
large-v3-turbo int8_float16; extra workers on one model cost only their
decode workspace.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from audio_intel.config import Config
from audio_intel.transcribe.segments import segment_from_whisper
from audio_intel.types import SpeechSegment
from faster_whisper import WhisperModel


@dataclass(frozen=True)
class WhisperRuntime:
    """Immutable faster-whisper decode settings shared across model copies."""

    model: str
    device: str
    compute_type: str
    download_root: str = ""
    cpu_threads: int = 2
    beam_size: int = 5
    temperatures: tuple[float, ...] = (0.0,)
    compression_ratio_threshold: float = 2.4
    log_prob_threshold: float = -1.0
    no_speech_threshold: float = 0.6
    hallucination_silence_s: float = 0.0
    word_timestamps: bool = True
    lang_min_prob: float = 0.5
    vad_filter: bool = False

    @classmethod
    def from_server(cls, cfg: Config) -> WhisperRuntime:
        """Build runtime from HTTP service environment config."""
        return cls(
            model=cfg.model,
            device=cfg.device,
            compute_type=cfg.compute_type,
            download_root=cfg.download_root,
            cpu_threads=cfg.cpu_threads,
            beam_size=cfg.beam_size,
            temperatures=cfg.temperatures,
            compression_ratio_threshold=cfg.compression_ratio_threshold,
            log_prob_threshold=cfg.log_prob_threshold,
            no_speech_threshold=cfg.no_speech_threshold,
            hallucination_silence_s=cfg.hallucination_silence_s,
            lang_min_prob=cfg.lang_min_prob,
        )


@dataclass
class ClipTranscription:
    """Result of transcribing one clip or file (before merging into a transcript)."""

    segments: list[SpeechSegment]
    language: str
    language_probability: float


class WhisperEngine:
    """Shared faster-whisper wrapper used by the HTTP service."""

    def __init__(self, runtime: WhisperRuntime) -> None:
        self.runtime = runtime
        self._model: WhisperModel | None = None
        self._workers = 0
        # One slot per CTranslate2 worker: a caller past the last free worker
        # waits here, as it used to wait for a free model copy.
        self._slots = threading.Semaphore(0)
        self._init_lock = threading.Lock()

    @property
    def workers(self) -> int:
        """Number of parallel decode workers the loaded model was built with."""
        return self._workers

    @staticmethod
    def validate_cuda(device: str) -> None:
        """Fail fast when ``device`` is ``cuda`` but no GPU is available."""
        if device != "cuda":
            return
        try:
            import ctranslate2
        except ImportError as exc:
            raise RuntimeError("ctranslate2 is required for GPU Whisper inference") from exc
        if ctranslate2.get_cuda_device_count() == 0:
            raise RuntimeError("whisper.device is 'cuda' but no CUDA GPU is available")

    def ensure_workers(self, num_workers: int = 1) -> None:
        """Load the model with at least ``num_workers`` decode workers (validates CUDA first).

        Idempotent. CTranslate2 fixes the worker count at load time, so growing
        it loads a model with the larger count and swaps it in; decodes already
        running finish on the old one, which is freed when they let go of it.
        """
        num_workers = max(1, num_workers)
        if self._model is not None and self._workers >= num_workers:
            return
        self.validate_cuda(self.runtime.device)
        with self._init_lock:
            if self._model is not None and self._workers >= num_workers:
                return
            self._model = self._create_model(num_workers)
            added = num_workers - self._workers
            self._workers = num_workers
            for _ in range(added):
                self._slots.release()

    def _create_model(self, num_workers: int) -> WhisperModel:
        kwargs: dict[str, Any] = {
            "device": self.runtime.device,
            "compute_type": self.runtime.compute_type,
            "cpu_threads": self.runtime.cpu_threads,
            "num_workers": num_workers,
        }
        if self.runtime.download_root:
            kwargs["download_root"] = self.runtime.download_root
        return WhisperModel(self.runtime.model, **kwargs)

    def transcribe_array(
        self,
        clip: Any,
        *,
        language: str | None,
        time_offset: float = 0.0,
        normalize_text: bool = True,
        word_timestamps: bool | None = None,
    ) -> ClipTranscription:
        """Transcribe an in-memory float32 waveform (HTTP chunked path).

        ``time_offset`` shifts segment timestamps when the clip is a slice of a longer file.
        ``word_timestamps`` overrides the runtime default (disabled when CTC will replace words).
        """
        if self._model is None:
            self.ensure_workers(1)
        self._slots.acquire()
        try:
            model = self._model
            assert model is not None
            return self._decode(
                model,
                clip,
                language=language,
                time_offset=time_offset,
                normalize_text=normalize_text,
                word_timestamps=word_timestamps,
            )
        finally:
            self._slots.release()

    def _decode(
        self,
        model: WhisperModel,
        clip: Any,
        *,
        language: str | None,
        time_offset: float = 0.0,
        normalize_text: bool = True,
        word_timestamps: bool | None = None,
    ) -> ClipTranscription:
        runtime = self.runtime
        use_word_timestamps = (
            runtime.word_timestamps if word_timestamps is None else word_timestamps
        )
        seg_iter, info = model.transcribe(
            clip,
            language=language,
            beam_size=runtime.beam_size,
            temperature=runtime.temperatures,
            compression_ratio_threshold=runtime.compression_ratio_threshold,
            log_prob_threshold=runtime.log_prob_threshold,
            no_speech_threshold=runtime.no_speech_threshold,
            vad_filter=False,
            word_timestamps=use_word_timestamps,
            hallucination_silence_threshold=(runtime.hallucination_silence_s or None),
            condition_on_previous_text=False,
        )

        trusted = (info.language_probability or 0.0) >= runtime.lang_min_prob
        detected_language = info.language if (info.language and trusted) else "unknown"
        language_probability = float(getattr(info, "language_probability", 0.0) or 0.0)

        segments: list[SpeechSegment] = []
        for index, seg in enumerate(seg_iter):
            raw_text = seg.text.strip()
            if not raw_text:
                continue

            chunk_lang = detected_language if detected_language != "unknown" else None
            segments.append(
                segment_from_whisper(
                    seg,
                    seg_id=index,
                    time_offset=time_offset,
                    language=chunk_lang,
                    language_probability=language_probability if chunk_lang else None,
                    normalize_text=normalize_text,
                )
            )

        return ClipTranscription(
            segments=segments,
            language=detected_language,
            language_probability=language_probability,
        )
