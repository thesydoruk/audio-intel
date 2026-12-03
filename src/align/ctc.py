"""CTC forced alignment for per-word timestamps (WhisperX models, own alignment code).

Whisper produces segment-level timestamps; this module refines them with a
language-specific wav2vec2 model. The model and its vocabulary come from WhisperX
(``whisperx.load_align_model``); the alignment itself runs in
:mod:`audio_intel.align.forced`, which does what ``whisperx.align`` does without
building a pandas table per segment. Alignment is best-effort: failed segments keep
Whisper timings and are flagged with ``alignment_failed``.

One copy of the model serves every request: a forward pass keeps no state, so
concurrent requests call the same weights instead of each loading their own.

Used by the HTTP ``Transcriber`` when ``align=true`` in the request.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from audio_intel.align.forced import (
    LANGUAGES_WITHOUT_SPACES,
    align_segment,
    clean_characters,
    join_sentences,
)
from audio_intel.config import AlignmentConfig
from audio_intel.transcribe.segments import logprob_to_confidence
from audio_intel.types import SpeechSegment, TranscriptResult, Word

log = logging.getLogger("audio-intel")

SAMPLE_RATE = 16000
# wav2vec2's convolutional front end needs at least this many samples.
_MIN_MODEL_SAMPLES = 400
# Gap-filling methods :mod:`audio_intel.align.forced` implements; any other value of
# ``WORD_ALIGN_INTERPOLATE_METHOD`` goes through ``whisperx.align`` as before.
_OWN_INTERPOLATION = ("nearest", "linear")

GpuGuard = Callable[[], AbstractContextManager[Any]]


def _audio_seconds(audio: Any) -> float | None:
    """Length of a 16 kHz waveform (array or tensor, samples on the last axis)."""
    shape = getattr(audio, "shape", None)
    return shape[-1] / SAMPLE_RATE if shape else None


class CTCAligner:
    """Forced alignment with a WhisperX wav2vec2 CTC model."""

    def __init__(
        self,
        config: AlignmentConfig,
        *,
        language: str,
        device: str,
    ) -> None:
        self.config = config
        self.device = config.device or device
        self.language = language
        self._loaded: tuple[Any, Any] | None = None
        self._splitter: Any | None = None
        self._load_lock = threading.Lock()

    def ensure_ready(self, num_workers: int = 1) -> None:
        """Load the align model. ``num_workers`` is accepted for callers that sized a pool."""
        del num_workers
        try:
            import whisperx  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "WhisperX is required for CTC alignment. Install with: pip install -e '.[align]'"
            ) from exc
        self._model()

    def release(self) -> None:
        """Drop the align model."""
        with self._load_lock:
            self._loaded = None
            self._splitter = None

    def _model(self) -> tuple[Any, Any]:
        loaded = self._loaded
        if loaded is not None:
            return loaded
        with self._load_lock:
            if self._loaded is None:
                self._loaded = self._create_model()
            return self._loaded

    def _sentence_splitter(self) -> Any:
        """The Punkt sentence splitter WhisperX uses for this language (English otherwise)."""
        splitter = self._splitter
        if splitter is not None:
            return splitter
        with self._load_lock:
            if self._splitter is None:
                import nltk
                from nltk.data import load as nltk_load
                from whisperx.utils import PUNKT_LANGUAGES

                punkt = PUNKT_LANGUAGES.get(self.language, "english")
                resource = f"tokenizers/punkt_tab/{punkt}.pickle"
                try:
                    self._splitter = nltk_load(resource)
                except LookupError:
                    nltk.download("punkt_tab", quiet=True)
                    self._splitter = nltk_load(resource)
            return self._splitter

    def align_transcript(
        self,
        transcript: TranscriptResult,
        *,
        audio_path: str | None = None,
        audio: Any | None = None,
        gpu_guard: GpuGuard | None = None,
    ) -> TranscriptResult:
        """Run CTC alignment and return a copy of ``transcript`` with word timings.

        ``audio_path`` overrides ``transcript.source_audio`` when the prepared
        16 kHz workspace WAV should be used instead of the original upload path.
        ``audio`` is a 16 kHz mono float32 window; when set, the file is not loaded.
        Segment times must already be relative to that window.
        ``gpu_guard`` is entered for the model's forward passes only, so the CPU part
        of the alignment does not keep a GPU token from other requests.
        """
        try:
            import whisperx
        except ImportError as exc:
            raise ImportError(
                "WhisperX is required for CTC alignment. Install with: pip install -e '.[align]'"
            ) from exc

        if not transcript.segments:
            return transcript

        guard = gpu_guard or nullcontext
        align_model, metadata = self._model()
        if audio is None:
            source_audio = audio_path or transcript.source_audio
            audio = whisperx.load_audio(source_audio)
        wx_segments = [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "avg_logprob": seg.avg_logprob,
            }
            for seg in transcript.segments
        ]

        if self.config.interpolate_method in _OWN_INTERPOLATION:
            aligned_segments = self._align(wx_segments, align_model, metadata, audio, guard)
        else:
            # ``whisperx.align`` returns one entry per sentence: call it per segment
            # so the sentences of each can be put back together.
            aligned_segments = []
            audio_s = _audio_seconds(audio)
            for segment in wx_segments:
                window = segment
                if audio_s is not None and segment["start"] < audio_s < segment["end"]:
                    window = {**segment, "end": audio_s}
                with guard():
                    sentences = whisperx.align(
                        [window],
                        align_model,
                        metadata,
                        audio,
                        self.device,
                        interpolate_method=self.config.interpolate_method,
                        return_char_alignments=False,
                    )["segments"]
                aligned_segments.append(
                    join_sentences(
                        segment["text"], sentences, start_s=segment["start"], end_s=segment["end"]
                    )
                )

        segments = self._map_aligned_segments(
            transcript.segments,
            aligned_segments,
        )
        marked = sum(1 for seg in segments if seg.alignment_failed)
        stats = transcript.stats
        if stats is not None and marked:
            stats = replace(stats, marked_alignment_failed=stats.marked_alignment_failed + marked)
        return TranscriptResult(
            video_id=transcript.video_id,
            source_audio=transcript.source_audio,
            language=transcript.language,
            duration_sec=transcript.duration_sec,
            segments=segments,
            transcribed_at=transcript.transcribed_at,
            aligned_at=datetime.now(timezone.utc).isoformat(),
            stats=stats,
        )

    def _align(
        self,
        wx_segments: list[dict],
        model: Any,
        metadata: dict,
        audio: Any,
        guard: GpuGuard,
    ) -> list[dict]:
        """One aligned entry per segment, with the word times ``whisperx.align`` gives.

        Computed without pandas; the sentences WhisperX would return as entries of
        their own are joined back into the segment they came from.
        """
        dictionary: dict[str, int] = metadata["dictionary"]
        language: str = metadata["language"]
        spaces = language not in LANGUAGES_WITHOUT_SPACES
        alignable = [
            index
            for index, segment in enumerate(wx_segments)
            if clean_characters(segment["text"], dictionary, spaces=spaces)[0]
        ]
        emissions = self._emissions(wx_segments, alignable, model, metadata["type"], audio, guard)
        audio_s = _audio_seconds(audio)

        splitter = self._sentence_splitter()
        aligned: list[dict] = []
        for index, segment in enumerate(wx_segments):
            start, end, text = segment["start"], segment["end"], segment["text"]
            sentences = None
            emission = emissions.get(index)
            if emission is not None:
                sentences = align_segment(
                    emission,
                    text,
                    dictionary,
                    list(splitter.span_tokenize(text)),
                    start_s=start,
                    # The emission covers the audio there is: a segment Whisper ends
                    # after the audio would have its frames spread over time that
                    # does not exist, and every word time stretched with them.
                    end_s=end if audio_s is None else min(end, audio_s),
                    language=language,
                    interpolate_method=self.config.interpolate_method,
                )
            if sentences is None:
                log.warning("Failed to align segment (%r); keeping Whisper's timing", text[:80])
            aligned.append(join_sentences(text, sentences, start_s=start, end_s=end))
        return aligned

    def _emissions(
        self,
        wx_segments: list[dict],
        indices: list[int],
        model: Any,
        model_type: str,
        audio: Any,
        guard: GpuGuard,
    ) -> dict[int, Any]:
        """``[frames, symbols]`` log-probabilities of each segment's own audio.

        One forward pass per segment, as WhisperX does: the model normalises over the
        whole input, so padding segments into one batch would change their scores.
        """
        import torch

        waveform = audio if torch.is_tensor(audio) else torch.from_numpy(audio)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        max_duration_s = waveform.shape[1] / SAMPLE_RATE
        out: dict[int, Any] = {}
        with guard(), torch.inference_mode():
            for index in indices:
                segment = wx_segments[index]
                if segment["start"] >= max_duration_s:
                    continue
                piece = waveform[
                    :, int(segment["start"] * SAMPLE_RATE) : int(segment["end"] * SAMPLE_RATE)
                ]
                lengths = None
                if piece.shape[-1] < _MIN_MODEL_SAMPLES:
                    lengths = torch.as_tensor([piece.shape[-1]]).to(self.device)
                    piece = torch.nn.functional.pad(
                        piece, (0, _MIN_MODEL_SAMPLES - piece.shape[-1])
                    )
                if model_type == "torchaudio":
                    scores, _ = model(piece.to(self.device), lengths=lengths)
                elif model_type == "huggingface":
                    scores = model(piece.to(self.device)).logits
                else:
                    raise NotImplementedError(f"Align model of type {model_type} not supported.")
                out[index] = torch.log_softmax(scores, dim=-1)[0].cpu().numpy()
        return out

    def _create_model(self) -> tuple[Any, Any]:
        import whisperx

        return whisperx.load_align_model(
            language_code=self.language,
            device=self.device,
            model_name=self.config.model,
        )

    def _map_aligned_segments(
        self,
        original_segments: list[SpeechSegment],
        aligned_segments: list[dict],
    ) -> list[SpeechSegment]:
        """Merge WhisperX output back into :class:`~audio_intel.types.SpeechSegment` objects.

        A segment is marked ``alignment_failed`` when aligned words are missing
        or lack ``start`` / ``end`` after ``align()``.
        """
        fallback_by_index = {seg.id: seg for seg in original_segments}
        mapped: list[SpeechSegment] = []

        for idx, seg in enumerate(aligned_segments):
            words: list[Word] = []
            for word in seg.get("words", []):
                if "start" not in word or "end" not in word:
                    continue
                words.append(
                    Word(
                        word=str(word.get("word", "")).strip(),
                        start=float(word["start"]),
                        end=float(word["end"]),
                        probability=float(word.get("score", 0.0)),
                    )
                )

            fallback = fallback_by_index.get(idx) or (
                original_segments[idx] if idx < len(original_segments) else None
            )
            start = float(seg["start"])
            end = float(seg["end"])
            if words:
                start = words[0].start
                end = words[-1].end

            text = str(seg.get("text", "")).strip()
            alignment_failed = bool(text) and not words
            avg_logprob = float(seg.get("avg_logprob", fallback.avg_logprob if fallback else -0.5))
            # Alignment only moves timestamps: Whisper's confidence and the speaker
            # label (if diarization already ran) carry over unchanged.
            confidence = fallback.confidence if fallback else None
            if confidence is None:
                confidence = logprob_to_confidence(avg_logprob)

            mapped.append(
                SpeechSegment(
                    id=idx,
                    start=start,
                    end=end,
                    text=text,
                    avg_logprob=avg_logprob,
                    no_speech_prob=float(fallback.no_speech_prob if fallback else 0.0),
                    compression_ratio=float(fallback.compression_ratio if fallback else 1.0),
                    words=words,
                    language=fallback.language if fallback else None,
                    language_probability=(fallback.language_probability if fallback else None),
                    alignment_failed=alignment_failed,
                    speaker_id=fallback.speaker_id if fallback else None,
                    confidence=confidence,
                )
            )

        return mapped
