from __future__ import annotations

import logging
from abc import abstractmethod

import numpy as np
from audio_intel.separate.audio.resample import resample_audio
from audio_intel.separate.models.base import (
    SpeakerEmbedder,
    TargetSpeakerExtractor,
    cosine_similarity,
    normalize_audio,
)
from audio_intel.separate.models.tse.adaptive_wiener import AdaptiveWienerTSE

log = logging.getLogger(__name__)

# Fit of the separated sources to the mixture (``source_gains``): the smallest singular
# value kept, relative to the largest (0.05 treats sources correlated above ~0.995 as
# one), and the largest level a fitted source may have relative to the mixture.
_FIT_RCOND = 0.05
_FIT_MAX_RATIO = 2.0


def pick_source(
    own: list[float | None], competing: list[float | None] | None = None
) -> tuple[int, float]:
    """Which separated source is the target speaker's.

    ``own[i]`` is the similarity of source ``i`` to the target's profile,
    ``competing[i]`` to the profile of the other speaker talking in the region;
    ``None`` marks a source that is silent or not finite, or a profile that is
    not known. Returns the index and the score that decided.

    - Both profiles known: the sources are given to the two speakers together.
      The target gets source ``i`` and the other speaker source ``j != i`` so
      that ``own[i] + competing[j]`` is largest. Taken alone, each speaker would
      take the source nearest to their profile, and when both profiles lean
      towards the same source (the louder voice, as a rule) that source lands on
      both tracks and the other voice is lost.
    - Only the other speaker's profile known: the target gets the source that is
      least like the other speaker.
    - Otherwise the source nearest to the target's profile.
    """
    valid = [i for i, v in enumerate(own) if v is not None]
    usable = (
        [i for i, v in enumerate(competing) if v is not None and i < len(own)]
        if competing is not None
        else []
    )
    if valid and len(usable) >= 2:
        best = max(
            ((own[i] + max(competing[j] for j in usable if j != i), i) for i in valid),
            key=lambda pair: pair[0],
        )
        return best[1], float(best[0])
    if not valid and usable:
        index = min(usable, key=lambda i: competing[i])
        return index, float(-competing[index])
    if not valid:
        return 0, -2.0
    index = max(valid, key=lambda i: own[i])
    return index, float(own[index])


def source_gains(mixture: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """One gain per separated source, so that the scaled sources add up to the mixture.

    A separator returns its sources at a level of its own: MossFormer2 some 35 dB over
    the input, SepFormer each source at a scale and polarity of its own. A peak limit
    afterwards would leave every overlap region as loud as the limit, whatever the voice
    was. The sources of a good separation add up to the mixture, so the least-squares
    fit of the mixture on the sources puts each voice back at the level it has in the
    recording, and at the polarity it has there, which the crossfade into the
    single-speaker audio around the region needs.

    The fit is made on the sources at unit energy, and directions the sources barely
    differ in are left out of it, so two nearly equal sources share the mixture instead
    of cancelling each other at a huge gain. If a source still comes out well above the
    mixture, every source is fitted alone, which cannot exceed the mixture. A silent or
    non-finite source keeps the gain 1.0.
    """
    count = sources.shape[0]
    gains = np.ones(count, dtype=np.float64)
    m = min(len(mixture), sources.shape[-1])
    mix = np.asarray(mixture[:m], dtype=np.float64)
    src = sources[:, :m].astype(np.float64)
    norms = np.sqrt((src * src).sum(axis=1))
    mix_norm = float(np.sqrt(mix @ mix))
    usable = [i for i in range(count) if np.isfinite(norms[i]) and norms[i] > 1e-6]
    if not usable or not np.isfinite(mix_norm) or mix_norm < 1e-6:
        return gains
    unit = src[usable] / norms[usable, None]
    alone = unit @ mix
    try:
        fitted = np.linalg.lstsq(unit.T, mix, rcond=_FIT_RCOND)[0]
    except np.linalg.LinAlgError:  # pragma: no cover - SVD of finite input converges
        fitted = alone
    if not np.isfinite(fitted).all() or np.max(np.abs(fitted)) > _FIT_MAX_RATIO * mix_norm:
        fitted = alone
    gains[usable] = fitted / norms[usable]
    return gains


class BlindSeparationTSE(TargetSpeakerExtractor):
    """Target speaker extraction for overlap regions: blind separation, then speaker matching.

    Overlap regions are short and local, so a fixed-N blind separator is a sound
    choice *there* even though it is the wrong tool for the whole recording. The
    region is split into N sources, the sources are brought back to the level
    of the region (:func:`source_gains`), every source is embedded with the
    same speaker encoder that built the profiles, and :func:`pick_source` decides
    which one is the target's. Long regions are processed in overlapping
    windows with the choice made per window, so a permutation between windows
    cannot swap the speakers.

    A subclass loads its separator (``_load_model``) and runs it
    (``_separate_sources``). When the separator or the embedder is unavailable
    the extractor falls back to :class:`AdaptiveWienerTSE`, so the pipeline
    always produces output.
    """

    sample_rate = 16000
    model_sample_rate = 16000

    def __init__(
        self,
        cfg: dict | None = None,
        *,
        embedder: SpeakerEmbedder | None = None,
        device: str = "cuda",
        dtype: str = "float32",
    ) -> None:
        super().__init__(device=device, dtype=dtype)
        cfg = cfg or {}
        self.cfg = cfg
        self.sample_rate = int(cfg.get("sample_rate", 16000))
        self.window_s = float(cfg.get("window_seconds", 8.0))
        self.window_overlap_s = float(cfg.get("window_overlap_seconds", 1.0))
        self.min_similarity = float(cfg.get("min_source_similarity", -1.0))
        self.embedder = embedder
        self._model = None
        self._fallback = AdaptiveWienerTSE(cfg=cfg, device="cpu", dtype="float32")
        self.load_error: str | None = None

    # ----------------------------------------------------------------- lifecycle
    @abstractmethod
    def _load_model(self) -> object:
        """Load and return the separator (on ``self.device``)."""

    @abstractmethod
    def _separate_sources(self, piece: np.ndarray) -> np.ndarray:
        """``piece`` (mono, ``model_sample_rate``, peak below 1) -> sources ``(n_src, T)``."""

    def load(self) -> None:
        self._fallback.load()
        try:
            self._model = self._load_model()
        except Exception as exc:  # pragma: no cover - depends on optional deps / network
            self._model = None
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.warning(
                "%s TSE unavailable (%s); falling back to adaptive Wiener TSE for overlaps.",
                self.name,
                self.load_error,
            )
        self._loaded = True

    def unload(self) -> None:
        self._model = None
        self._fallback.unload()
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    # ----------------------------------------------------------------- separate
    def separate(self, clip: np.ndarray) -> np.ndarray | None:
        """The separator's sources ``(n_src, T)`` for ``clip`` (mono, ``model_sample_rate``).

        No speaker matching: the caller reads the sources itself (the label cleanup asks
        whether a stretch holds one voice or two). The clip is brought to a peak of 0.9
        first. None when the separator did not load.
        """
        self.ensure_loaded()
        if self._model is None:
            return None
        piece = np.asarray(clip, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(piece))) if len(piece) else 0.0
        if peak > 0:
            piece = piece * (0.9 / peak)
        return np.asarray(self._separate_sources(piece), dtype=np.float32)

    # ------------------------------------------------------------------ extract
    def extract(
        self,
        mixture: np.ndarray,
        sample_rate: int,
        *,
        target_embedding: np.ndarray | None = None,
        competing_embedding: np.ndarray | None = None,
        reference_audio: np.ndarray | None = None,
        reference_sample_rate: int | None = None,
    ) -> np.ndarray:
        self.ensure_loaded()
        mix = np.asarray(mixture, dtype=np.float32).reshape(-1)
        if sample_rate != self.sample_rate:
            mix = resample_audio(mix, sample_rate, self.sample_rate)

        can_match = (
            self._model is not None
            and self.embedder is not None
            and (
                target_embedding is not None
                or competing_embedding is not None
                or reference_audio is not None
            )
        )
        if not can_match:
            return self._fallback.extract(
                mix,
                self.sample_rate,
                target_embedding=target_embedding,
                reference_audio=reference_audio,
                reference_sample_rate=reference_sample_rate,
            )

        if target_embedding is None and reference_audio is not None:
            ref = np.asarray(reference_audio, dtype=np.float32).reshape(-1)
            ref_sr = int(reference_sample_rate or sample_rate)
            target_embedding = self.embedder.embed(ref, ref_sr)
        target = _vector(target_embedding)
        competing = _vector(competing_embedding)

        work = mix
        if self.sample_rate != self.model_sample_rate:
            work = resample_audio(work, self.sample_rate, self.model_sample_rate)

        out = self._extract_windowed(work, target, competing)

        if self.model_sample_rate != self.sample_rate:
            out = resample_audio(out, self.model_sample_rate, self.sample_rate)
        if len(out) < len(mix):
            out = np.pad(out, (0, len(mix) - len(out)))
        return normalize_audio(out[: len(mix)])

    def _extract_windowed(
        self, mix: np.ndarray, target: np.ndarray | None, competing: np.ndarray | None
    ) -> np.ndarray:
        sr = self.model_sample_rate
        win = max(int(self.window_s * sr), sr)
        hop_overlap = int(self.window_overlap_s * sr)
        n = len(mix)
        if n <= win + hop_overlap:
            return self._separate_and_pick(mix, target, competing)

        out = np.zeros(n, dtype=np.float32)
        norm = np.zeros(n, dtype=np.float32)
        step = win - hop_overlap
        start = 0
        while start < n:
            end = min(n, start + win)
            piece = mix[start:end]
            picked = self._separate_and_pick(piece, target, competing)
            m = len(picked)
            window = np.ones(m, dtype=np.float32)
            fade = min(hop_overlap, m // 2)
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if start > 0:
                    window[:fade] = ramp
                if end < n:
                    window[-fade:] = ramp[::-1]
            out[start : start + m] += picked * window
            norm[start : start + m] += window
            if end >= n:
                break
            start += step
        norm[norm == 0] = 1.0
        return out / norm

    def _separate_and_pick(
        self, piece: np.ndarray, target: np.ndarray | None, competing: np.ndarray | None = None
    ) -> np.ndarray:
        assert self._model is not None and self.embedder is not None
        peak = float(np.max(np.abs(piece)) + 1e-8)
        scale = 0.9 / peak if peak > 0.9 else 1.0
        scaled = piece * scale
        sources = np.asarray(self._separate_sources(scaled), dtype=np.float32)
        sources = sources * source_gains(scaled, sources).astype(np.float32)[:, None]

        own: list[float | None] = []
        other: list[float | None] = []
        for src in sources:
            if not np.isfinite(src).all() or float(np.max(np.abs(src))) < 1e-5:
                own.append(None)
                other.append(None)
                continue
            emb = self.embedder.embed(src, self.model_sample_rate)
            own.append(None if target is None else cosine_similarity(emb, target))
            other.append(None if competing is None else cosine_similarity(emb, competing))
        index, score = pick_source(own, other if competing is not None else None)
        if own[index] is not None and own[index] < self.min_similarity:
            log.debug(
                "%s: best source similarity %.3f below floor; keeping anyway", self.name, score
            )
        picked = sources[index] / scale
        m = min(len(picked), len(piece))
        out = np.zeros(len(piece), dtype=np.float32)
        out[:m] = picked[:m]
        return out


def _vector(embedding: np.ndarray | None) -> np.ndarray | None:
    if embedding is None:
        return None
    return np.asarray(embedding, dtype=np.float32).reshape(-1)
