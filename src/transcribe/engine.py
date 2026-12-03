"""Unified faster-whisper transcription for the HTTP service.

``WhisperEngine`` loads the weights once and runs parallel chunk workers on
CTranslate2's own workers (``num_workers``), which share those weights on the
device. Separate ``WhisperModel`` copies cost ~0.9 GB of VRAM each for
large-v3-turbo int8_float16; extra workers on one model cost only their
decode workspace.

Windows of concurrent requests are decoded together. faster-whisper decodes one
30 s window at a time: an encoder pass, then a beam search that spends most of its
time starting small GPU operations, one decoder step after another. Several windows
in one beam search share those steps. :class:`_SharedDecoder` stands between
faster-whisper and the CTranslate2 model for that: it holds back the encoder pass of
a window until its first decode is asked for, and a
:class:`~audio_intel.common.micro_batch.MicroBatcher` runs the windows that are
waiting at that moment as one encode and one generate call. Everything faster-whisper
does around that call (the temperature fallback, the no-speech rule, the split by
timestamps) is its own code, unchanged, and runs per window as before.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
from audio_intel.common.micro_batch import MicroBatcher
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
    #: Windows of concurrent requests decoded in one call (1 = one at a time).
    batch_windows: int = 1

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
            batch_windows=cfg.whisper_batch_windows,
        )


@dataclass
class ClipTranscription:
    """Result of transcribing one clip or file (before merging into a transcript)."""

    segments: list[SpeechSegment]
    language: str
    language_probability: float


GpuGuard = Callable[[], AbstractContextManager[Any]]


class _PendingEncoding:
    """Features of one window whose encoder pass waits for the batch it will run in."""

    __slots__ = ("features", "output", "storage", "to_cpu")

    def __init__(self, storage: Any, to_cpu: bool) -> None:
        self.storage = storage  # keeps the memory behind ``features`` alive
        self.features = np.asarray(storage)
        self.to_cpu = to_cpu
        self.output: Any | None = None


@dataclass
class _DecodeJob:
    """One window's first decode, queued for a shared encode + generate call."""

    features: np.ndarray
    prompt: list[int]
    options: dict[str, Any]

    @property
    def key(self) -> tuple:
        """Jobs with the same key can share a call.

        That takes the same input shape, the same decode options, and prompts of one
        length (CTranslate2 does not pad them).
        """
        frozen = tuple(
            (name, tuple(value) if isinstance(value, list) else value)
            for name, value in sorted(self.options.items())
        )
        return (self.features.shape, len(self.prompt), frozen)


class _SharedDecoder:
    """Stands in for the CTranslate2 Whisper model inside faster-whisper.

    Calls pass straight through, each under the caller's GPU guard, except the pair
    faster-whisper makes for every window: ``encode`` then ``generate`` with the beam
    search options. When the calling thread asked for it (see
    :meth:`WhisperEngine.transcribe_array`), ``encode`` returns a placeholder and
    that ``generate`` joins a batch with the windows of other threads. A later call
    that needs the window's own encoder output (a fallback temperature, word
    timestamps, language detection) encodes it then.
    """

    def __init__(self, model: Any, engine: WhisperEngine) -> None:
        self._model = model
        self._engine = engine

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def encode(self, features: Any, to_cpu: bool = False) -> Any:
        if self._engine.sharing_decodes():
            return _PendingEncoding(features, to_cpu)
        with self._engine.gpu_guard()():
            return self._model.encode(features, to_cpu=to_cpu)

    def generate(self, encoder_output: Any, prompts: list[list[int]], **options: Any) -> Any:
        if isinstance(encoder_output, _PendingEncoding):
            first_pass = (
                encoder_output.output is None
                and len(prompts) == 1
                and "sampling_temperature" not in options
            )
            if first_pass:
                job = _DecodeJob(encoder_output.features, prompts[0], options)
                return self._engine.decode_shared(job)
            encoder_output = self._own_output(encoder_output)
        with self._engine.gpu_guard()():
            return self._model.generate(encoder_output, prompts, **options)

    def detect_language(self, encoder_output: Any) -> Any:
        encoder_output = self._own_output(encoder_output)
        with self._engine.gpu_guard()():
            return self._model.detect_language(encoder_output)

    def align(self, encoder_output: Any, *args: Any, **kwargs: Any) -> Any:
        encoder_output = self._own_output(encoder_output)
        with self._engine.gpu_guard()():
            return self._model.align(encoder_output, *args, **kwargs)

    def _own_output(self, encoder_output: Any) -> Any:
        """The window's encoder output, encoded now if a shared call has not done it.

        Takes the GPU guard itself: call it before entering the guard, never inside
        (one token may be all there is).
        """
        if not isinstance(encoder_output, _PendingEncoding):
            return encoder_output
        if encoder_output.output is None:
            with self._engine.gpu_guard()():
                encoder_output.output = self._model.encode(
                    encoder_output.storage, to_cpu=encoder_output.to_cpu
                )
        return encoder_output.output


class WhisperEngine:
    """Shared faster-whisper wrapper used by the HTTP service."""

    def __init__(self, runtime: WhisperRuntime) -> None:
        self.runtime = runtime
        self._model: WhisperModel | None = None
        self._ct2: Any | None = None  # the CTranslate2 model behind ``_model``
        self._workers = 0
        self._init_lock = threading.Lock()
        self._local = threading.local()
        self._batcher: MicroBatcher[_DecodeJob, Any] = MicroBatcher(
            self._run_decode_batch, max_batch=max(1, runtime.batch_windows), name="whisper-decode"
        )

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
            model = self._create_model(num_workers)
            # faster-whisper reaches CTranslate2 through ``model.model``: put the
            # shared decoder there, keep the real model for the batch worker.
            self._ct2 = model.model
            model.model = _SharedDecoder(self._ct2, self)
            self._model = model
            self._workers = num_workers
            self._batcher.ensure_workers(num_workers)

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
        gpu_guard: GpuGuard | None = None,
    ) -> ClipTranscription:
        """Transcribe an in-memory float32 waveform (HTTP chunked path).

        ``time_offset`` shifts segment timestamps when the clip is a slice of a longer file.
        ``word_timestamps`` overrides the runtime default (disabled when CTC will replace words).
        ``gpu_guard`` is entered around every call into the model (a GPU token): by this
        thread for a call of its own, by the batch worker for a shared decode. Feature
        extraction and the text handling around the calls run outside it.
        """
        if self._model is None:
            self.ensure_workers(1)
        model = self._model
        assert model is not None
        use_word_timestamps = (
            self.runtime.word_timestamps if word_timestamps is None else word_timestamps
        )
        self._local.guard = gpu_guard
        # Whisper's own word timestamps need each window's encoder output afterwards,
        # so sharing the encode would only add a second one.
        self._local.share = self.runtime.batch_windows > 1 and not use_word_timestamps
        try:
            return self._decode(
                model,
                clip,
                language=language,
                time_offset=time_offset,
                normalize_text=normalize_text,
                word_timestamps=word_timestamps,
            )
        finally:
            self._local.guard = None
            self._local.share = False

    def gpu_guard(self) -> GpuGuard:
        """The guard of the request this thread is decoding for (a no-op without one)."""
        return getattr(self._local, "guard", None) or nullcontext

    def sharing_decodes(self) -> bool:
        """Whether this thread's windows join the shared decode."""
        return bool(getattr(self._local, "share", False))

    def decode_shared(self, job: _DecodeJob) -> list[Any]:
        """The first decode of one window, run together with other threads' windows."""
        return self._batcher.submit([job], guard=getattr(self._local, "guard", None))

    def batching(self) -> dict:
        """Decode calls and windows so far, for ``/health``."""
        return self._batcher.snapshot()

    def _run_decode_batch(self, jobs: list[_DecodeJob]) -> list[Any]:
        """One encode and one generate call per group of compatible windows (batch worker)."""
        import ctranslate2

        model = self._ct2
        assert model is not None
        to_cpu = model.device == "cuda" and len(model.device_index) > 1
        groups: dict[tuple, list[int]] = {}
        for index, job in enumerate(jobs):
            groups.setdefault(job.key, []).append(index)
        results: list[Any] = [None] * len(jobs)
        for indices in groups.values():
            features = np.concatenate([jobs[i].features for i in indices], axis=0)
            encoded = model.encode(ctranslate2.StorageView.from_array(features), to_cpu=to_cpu)
            generated = model.generate(
                encoded, [jobs[i].prompt for i in indices], **jobs[indices[0]].options
            )
            for index, result in zip(indices, generated, strict=True):
                results[index] = result
        return results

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
