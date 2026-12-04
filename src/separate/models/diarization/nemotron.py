from __future__ import annotations

import logging

import numpy as np
from audio_intel.separate.audio.resample import resample_audio
from audio_intel.separate.models.base import Diarizer
from audio_intel.separate.types import DiarizationResult, DiarizationSegment, TimeSpan

log = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "nvidia/Nemotron-3-Diarization"


class NemotronDiarizer(Diarizer):
    """NVIDIA Nemotron-3-Diarization through ``transformers``.

    An end-to-end model: it labels every frame with the speakers talking in it,
    overlaps included, and needs no clustering and no embedding pass. On short
    scenes with overlapped speech it confuses speakers far less often than
    pyannote community-1 (``docs/separate/MODEL_SELECTION.md`` has the numbers);
    its weak side is an extra label now and then, which the pipeline's label
    cleanup merges back.

    The model takes no speaker-count hints, so ``min_speakers`` and
    ``max_speakers`` are ignored.
    """

    name = "nemotron3"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        device: str = "cuda",
        dtype: str = "float32",
    ) -> None:
        super().__init__(device=device, dtype=dtype)
        self.model_id = model_id
        self._processor = None
        self._model = None

    def load(self) -> None:
        import torch

        try:
            import transformers
            from transformers import AutoModelForAudioFrameClassification, AutoProcessor

            processor = AutoProcessor.from_pretrained(self.model_id)
            model = AutoModelForAudioFrameClassification.from_pretrained(self.model_id)
        except Exception as exc:
            try:
                import transformers

                installed = transformers.__version__
            except ImportError:
                installed = "not installed"
            raise RuntimeError(
                f"Failed to load {self.model_id} (transformers {installed}). The model needs "
                'transformers 5.18 or newer (`pip install "transformers>=5.18,<6"`); or set '
                "`diarization.backend: pyannote_community1` to diarize with pyannote. "
                f"Error: {type(exc).__name__}: {exc}"
            ) from exc
        device = self.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA requested for %s but unavailable; running on CPU.", self.model_id)
            device = "cpu"
        self._model = model.to(device).eval()
        self._processor = processor
        self._loaded = True

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    def process(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        offset: float = 0.0,
    ) -> DiarizationResult:
        self.ensure_loaded()
        assert self._model is not None and self._processor is not None
        import torch

        _ = min_speakers, max_speakers
        wav = np.asarray(audio, dtype=np.float32).reshape(-1)
        model_sr = int(self._processor.feature_extractor.sampling_rate)
        if sample_rate != model_sr:
            wav = resample_audio(wav, sample_rate, model_sr)
        inputs = self._processor(wav, sampling_rate=model_sr).to(
            self._model.device, dtype=self._model.dtype
        )
        with torch.inference_mode():
            logits = self._model(**inputs).logits
        turns = self._processor.extract_speaker_dict(logits, inputs.attention_mask)[0]

        segments: list[DiarizationSegment] = []
        for turn in turns:
            start, end = float(turn["Start"]) + offset, float(turn["End"]) + offset
            if end > start:
                segments.append(
                    DiarizationSegment(
                        local_speaker=f"speaker_{turn['Speaker']}",
                        span=TimeSpan(start, end),
                        confidence=1.0,
                    )
                )
        segments.sort(key=lambda s: (s.span.start, s.span.end))
        return DiarizationResult(segments=segments, raw={"model": self.model_id})
