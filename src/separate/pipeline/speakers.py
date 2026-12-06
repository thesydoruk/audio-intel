"""Speaker labels and voice profiles from the recording itself.

Two things the pipeline needs before it can separate overlapped speech, neither
of which may depend on a voice sample or a cast list from outside:

- a voice profile per label, built only from the frames where the diarizer says
  that label talks **alone** (:func:`solo_vectors`). A turn that touches an
  overlap holds two voices, and a profile averaged from it is close to both
  sources of the separator, so the choice between them is a coin toss;
- a clean set of labels (:func:`clean_labels`, then :func:`one_voice_overlaps`
  for a short take): a diarizer that labels frame by frame leaves short spurious
  labels and now and then splits one voice in two.

Everything here works on 10 ms frames of the 16 kHz analysis signal.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from audio_intel.separate.types import DiarizationSegment, TimeSpan

FRAME_S = 0.01

Embed = Callable[[np.ndarray], np.ndarray]
Separate = Callable[[np.ndarray], "np.ndarray | None"]


def unit(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def label_activity(segments: list[DiarizationSegment], n_frames: int) -> dict[str, np.ndarray]:
    """Per label, a boolean mask of the 10 ms frames its turns cover."""
    activity: dict[str, np.ndarray] = {}
    for seg in segments:
        mask = activity.setdefault(seg.local_speaker, np.zeros(n_frames, dtype=bool))
        start = max(0, int(seg.span.start / FRAME_S))
        end = min(n_frames, int(np.ceil(seg.span.end / FRAME_S)))
        mask[start:end] = True
    return activity


def solo_frames(activity: dict[str, np.ndarray], label: str, margin_s: float) -> np.ndarray:
    """Frames where ``label`` talks and no other label does within ``margin_s``."""
    own = activity[label]
    others = np.zeros_like(own)
    for other, mask in activity.items():
        if other != label:
            others |= mask
    width = int(round(margin_s / FRAME_S))
    if width > 0 and others.any():
        kernel = np.ones(2 * width + 1, dtype=np.int32)
        others = np.convolve(others.astype(np.int32), kernel, mode="same") > 0
    return own & ~others


def frames_audio(audio: np.ndarray, frames: np.ndarray, sample_rate: int) -> np.ndarray:
    """The samples of the given frames, joined in time order."""
    hop = int(round(FRAME_S * sample_rate))
    index = np.flatnonzero(frames)
    index = index[index * hop + hop <= len(audio)]
    if not len(index):
        return np.zeros(0, dtype=np.float32)
    take = (index[:, None] * hop + np.arange(hop)[None, :]).reshape(-1)
    return np.ascontiguousarray(audio[take], dtype=np.float32)


def split_pieces(
    samples: np.ndarray,
    sample_rate: int,
    *,
    piece_s: float = 3.0,
    min_piece_s: float = 1.0,
    min_total_s: float = 0.5,
) -> list[np.ndarray]:
    """Cut joined audio into pieces to embed: ``piece_s`` each, a rest of ``min_piece_s`` kept.

    Less than ``min_piece_s`` in all is one piece if it reaches ``min_total_s``,
    and nothing otherwise: a profile from a quarter of a second is noise.
    """
    size = max(1, int(piece_s * sample_rate))
    pieces = [samples[i : i + size] for i in range(0, len(samples), size)]
    kept = [p for p in pieces if len(p) >= int(min_piece_s * sample_rate)]
    if kept:
        return kept
    return [samples] if len(samples) >= int(min_total_s * sample_rate) else []


def solo_vectors(
    audio: np.ndarray,
    sample_rate: int,
    segments: list[DiarizationSegment],
    embed: Embed,
    *,
    margin_s: float = 0.25,
    piece_s: float = 3.0,
    min_piece_s: float = 1.0,
    min_total_s: float = 0.5,
) -> tuple[dict[str, list[np.ndarray]], dict[str, float], dict[str, float]]:
    """Unit embeddings of every label's solo audio.

    Returns ``(vectors, solo_seconds, total_seconds)``. A label with less than
    ``min_total_s`` of solo audio has no entry in ``vectors``; the caller
    decides what stands in for its profile.
    """
    hop = int(round(FRAME_S * sample_rate))
    activity = label_activity(segments, len(audio) // hop + 1)
    vectors: dict[str, list[np.ndarray]] = {}
    solo_seconds: dict[str, float] = {}
    for label in activity:
        frames = solo_frames(activity, label, margin_s)
        solo_seconds[label] = float(frames.sum()) * FRAME_S
        pieces = split_pieces(
            frames_audio(audio, frames, sample_rate),
            sample_rate,
            piece_s=piece_s,
            min_piece_s=min_piece_s,
            min_total_s=min_total_s,
        )
        if pieces:
            vectors[label] = [unit(embed(piece)) for piece in pieces]
    total_seconds = {label: float(mask.sum()) * FRAME_S for label, mask in activity.items()}
    return vectors, solo_seconds, total_seconds


def mean_vector(vectors: list[np.ndarray]) -> np.ndarray:
    return unit(np.mean(np.stack(vectors, axis=0), axis=0))


def rename_labels(
    segments: list[DiarizationSegment], mapping: dict[str, str]
) -> list[DiarizationSegment]:
    """Rename labels; turns of one label that touch or overlap after the rename become one."""
    by_label: dict[str, list[DiarizationSegment]] = {}
    for seg in segments:
        by_label.setdefault(mapping.get(seg.local_speaker, seg.local_speaker), []).append(seg)
    out: list[DiarizationSegment] = []
    for label, turns in by_label.items():
        turns = sorted(turns, key=lambda s: (s.span.start, s.span.end))
        start, end, confidence = turns[0].span.start, turns[0].span.end, turns[0].confidence
        for seg in turns[1:]:
            if seg.span.start <= end + 1e-6:
                end = max(end, seg.span.end)
                confidence = min(confidence, seg.confidence)
            else:
                out.append(DiarizationSegment(label, TimeSpan(start, end), confidence))
                start, end, confidence = seg.span.start, seg.span.end, seg.confidence
        out.append(DiarizationSegment(label, TimeSpan(start, end), confidence))
    out.sort(key=lambda s: (s.span.start, s.span.end))
    return out


def clean_labels(
    audio: np.ndarray,
    sample_rate: int,
    segments: list[DiarizationSegment],
    embed: Embed,
    *,
    min_label_s: float = 2.0,
    merge_similarity: float = 0.6,
    margin_s: float = 0.25,
    piece_s: float = 3.0,
    min_piece_s: float = 1.0,
    min_total_s: float = 0.5,
) -> tuple[list[DiarizationSegment], list[dict[str, object]]]:
    """Merge the labels that are not speakers of their own.

    1. A label with less than ``min_label_s`` of speech in all joins the label
       whose voice is nearest (its own solo audio against the others' profiles;
       with no solo audio, its turns as they are; with nothing to compare, the
       label that talks most).
    2. Two remaining labels whose profiles are at least ``merge_similarity``
       alike are one voice; the most alike pair first, the shorter label into
       the longer.

    Returns the segments and what was merged: ``{"from", "into", "reason"}``,
    ``reason`` being ``"short"`` or the similarity.
    """
    if len({s.local_speaker for s in segments}) < 2:
        return segments, []
    vectors, _, totals = solo_vectors(
        audio,
        sample_rate,
        segments,
        embed,
        margin_s=margin_s,
        piece_s=piece_s,
        min_piece_s=min_piece_s,
        min_total_s=min_total_s,
    )
    profiles = {label: mean_vector(vs) for label, vs in vectors.items()}
    labels = sorted(totals)
    long_labels = [label for label in labels if totals[label] >= min_label_s]
    mapping: dict[str, str] = {}
    merges: list[dict[str, object]] = []

    if long_labels:
        hop = int(round(FRAME_S * sample_rate))
        activity = label_activity(segments, len(audio) // hop + 1)
        candidates = [label for label in long_labels if label in profiles]
        for label in labels:
            if label in long_labels:
                continue
            voice = profiles.get(label)
            if voice is None:
                pieces = split_pieces(
                    frames_audio(audio, activity[label], sample_rate),
                    sample_rate,
                    piece_s=piece_s,
                    min_piece_s=min_piece_s,
                    min_total_s=min_total_s,
                )
                if pieces:
                    voice = mean_vector([unit(embed(piece)) for piece in pieces])
            if voice is not None and candidates:
                target = max(candidates, key=lambda other: float(profiles[other] @ voice))
            else:
                target = max(long_labels, key=lambda other: totals[other])
            mapping[label] = target
            merges.append({"from": label, "into": target, "reason": "short"})

    alive = [label for label in long_labels if label in profiles]
    while len(alive) > 1:
        similarity, a, b = max(
            (float(profiles[a] @ profiles[b]), a, b)
            for i, a in enumerate(alive)
            for b in alive[i + 1 :]
        )
        if similarity < merge_similarity:
            break
        keep, drop = (a, b) if totals[a] >= totals[b] else (b, a)
        for source, target in list(mapping.items()):
            if target == drop:
                mapping[source] = keep
        mapping[drop] = keep
        merges.append({"from": drop, "into": keep, "reason": round(similarity, 3)})
        alive.remove(drop)

    if not mapping:
        return segments, []
    return rename_labels(segments, mapping), merges


def one_voice_overlaps(
    audio: np.ndarray,
    sample_rate: int,
    segments: list[DiarizationSegment],
    separate: Separate,
    *,
    min_label_s: float = 2.0,
    max_weak_share: float = 0.02,
    min_overlap_s: float = 0.2,
    min_overlap_part: float = 1 / 3,
    pad_s: float = 0.5,
    max_seconds: float = 30.0,
) -> tuple[list[DiarizationSegment], list[dict[str, object]]]:
    """Join two labels whose shared frames hold one voice, in a take too short for profiles.

    Where no label reaches ``min_label_s`` (a bark, a short reply) :func:`clean_labels`
    has no long label to merge into and no profile to compare, so a voice the diarizer
    split in two stays two speakers. The frames the two labels share tell one voice from
    two without any profile: a two-source separator run on the take leaves one source
    nearly silent there when only one voice talks. If the labels share at least
    ``min_overlap_s`` and at least ``min_overlap_part`` of the shorter label's speech, and
    the separator's weaker source holds less than ``max_weak_share`` of the energy there,
    they are one voice: the shorter label joins the longer.

    Only a take with exactly two labels is judged. With three or more voices the two
    sources of the separator do not stand for two voices, and a recording with a label of
    ``min_label_s`` or more is left to the cleanup's own rules. Two labels that only hand
    over to each other (no shared frames) are left as they are: the separator puts
    consecutive voices in one source, so it cannot tell them apart.

    ``separate`` gets the analysis signal from ``pad_s`` before the first turn to ``pad_s``
    after the last (at most ``max_seconds``) and returns its sources ``(n_src, T)``, or None
    when there is no separator to ask. It is called only once everything else holds, so a
    recording this rule does not apply to never loads the separator for it.
    Returns the segments and the merge: ``{"from", "into", "reason": "one_voice",
    "weak_share"}``.
    """
    if max_weak_share <= 0 or len({s.local_speaker for s in segments}) != 2:
        return segments, []
    hop = int(round(FRAME_S * sample_rate))
    activity = label_activity(segments, len(audio) // hop + 1)
    (a, mask_a), (b, mask_b) = sorted(activity.items())
    seconds_a, seconds_b = float(mask_a.sum()) * FRAME_S, float(mask_b.sum()) * FRAME_S
    both = mask_a & mask_b
    shared = float(both.sum()) * FRAME_S
    if (
        max(seconds_a, seconds_b) >= min_label_s
        or shared < min_overlap_s
        or shared < min_overlap_part * min(seconds_a, seconds_b)
    ):
        return segments, []
    talking = mask_a | mask_b
    pad = int(round(pad_s / FRAME_S))
    first = max(0, int(np.argmax(talking)) - pad)
    last = min(len(talking), len(talking) - int(np.argmax(talking[::-1])) + pad)
    if (last - first) * FRAME_S > max_seconds:
        return segments, []
    separated = separate(audio[first * hop : last * hop])
    if separated is None:
        return segments, []
    sources = np.asarray(separated, dtype=np.float64)
    if sources.ndim != 2 or sources.shape[0] < 2:
        return segments, []
    frames = min(sources.shape[1] // hop, last - first)
    energy = (sources[:, : frames * hop].reshape(len(sources), frames, hop) ** 2).sum(axis=2)
    per_source = energy[:, both[first : first + frames]].sum(axis=1)
    total = float(per_source.sum())
    if total <= 0:
        return segments, []
    weak = 1.0 - float(per_source.max()) / total
    if weak >= max_weak_share:
        return segments, []
    keep, drop = (a, b) if seconds_a >= seconds_b else (b, a)
    merge = {"from": drop, "into": keep, "reason": "one_voice", "weak_share": round(weak, 4)}
    return rename_labels(segments, {drop: keep}), [merge]


def other_speaker(segments: list[DiarizationSegment], speaker: str, span: TimeSpan) -> str | None:
    """The other label that talks most inside ``span`` (None if nobody else does)."""
    share: dict[str, float] = {}
    for seg in segments:
        if seg.local_speaker == speaker:
            continue
        shared = seg.span.overlap(span)
        if shared > 0:
            share[seg.local_speaker] = share.get(seg.local_speaker, 0.0) + shared
    return max(share, key=lambda label: share[label]) if share else None
