"""Framewise class probabilities → timestamped sound events (model-agnostic, no torch).

A sound-event model scores every class on every frame; these helpers turn such a
``[frames, classes]`` matrix into discrete events on the request timeline. Noise is
controlled entirely with thresholds (no class subset is hard-coded):
  - ``smooth_s``       — moving average over this span before anything else.
  - ``min_score``      — a class must clear this framewise probability.
  - ``top_k``          — at most this many classes may be active per frame.
  - ``merge_gap_s``    — same-label events closer than this are merged.
  - ``min_duration_s`` — events shorter than this are dropped.
  - ``exclude_speech`` — drop AudioSet speech-family classes (ASR covers them).

Long audio is scored in overlapping windows (:func:`plan_aed_windows`); each window's
margins are trimmed (:func:`trim_window_framewise_probs`) so the windows tile the
timeline, and events meeting at a seam are merged (:func:`merge_sound_events`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def smooth_framewise(probs: np.ndarray, frames: int) -> np.ndarray:
    """Moving average of each class over ``frames`` frames (zero-padded at the edges).

    The same smoothing the detector was evaluated with: a single 40 ms frame of a
    laugh is noise, five of them in a row (0.2 s) are a chuckle.
    """
    if frames <= 1 or probs.ndim != 2 or probs.shape[0] < frames:
        return probs
    kernel = np.ones(frames, dtype=np.float32) / frames
    out = np.empty_like(probs, dtype=np.float32)
    for cls in range(probs.shape[1]):
        out[:, cls] = np.convolve(probs[:, cls].astype(np.float32), kernel, mode="same")
    return out


# AudioSet speech-family labels are recognised by these substrings; transcription
# already represents speech, so they are dropped from sound events by default.
_SPEECH_SUBSTRINGS = ("speech", "conversation", "narration", "monologue", "babbling")


def is_speech_label(label: str) -> bool:
    """True when an AudioSet label belongs to the speech family."""
    low = label.lower()
    return any(sub in low for sub in _SPEECH_SUBSTRINGS)


def _topk_active(probs: np.ndarray, min_score: float, top_k: int) -> np.ndarray:
    """Boolean ``[T, C]`` mask: class active when it clears ``min_score`` and is
    within the ``top_k`` highest-probability classes for that frame."""
    over = probs >= min_score
    num_classes = probs.shape[1]
    if top_k <= 0 or top_k >= num_classes:
        return over
    # Indices of the top_k classes per frame; mark them, then AND with threshold.
    top_idx = np.argpartition(-probs, top_k - 1, axis=1)[:, :top_k]
    top_mask = np.zeros_like(over)
    np.put_along_axis(top_mask, top_idx, True, axis=1)
    return over & top_mask


def _runs(active: np.ndarray, merge_gap_frames: int) -> list[tuple[int, int]]:
    """Contiguous ``True`` runs in a 1-D boolean array as ``(start, end_exclusive)``.

    Runs separated by a gap of at most ``merge_gap_frames`` are merged.
    """
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, on in enumerate(active):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(active)))

    if not runs or merge_gap_frames <= 0:
        return runs

    merged: list[tuple[int, int]] = [runs[0]]
    for s, e in runs[1:]:
        ps, pe = merged[-1]
        if s - pe <= merge_gap_frames:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def events_from_framewise(
    probs: np.ndarray,
    frame_dt: float,
    labels: Sequence[str],
    *,
    min_score: float,
    top_k: int,
    merge_gap_s: float,
    min_duration_s: float,
    exclude_speech: bool,
    prompt_allowlist: Sequence[str],
) -> list[dict]:
    """Convert framewise class probabilities into timestamped sound events.

    @param probs — ``[frames, classes]`` framewise probabilities (0–1).
    @param frame_dt — seconds per frame.
    @returns events ``{kind, start, end, label, index, score, prompt_relevant}``
      sorted by start time (then descending score).
    """
    if probs.ndim != 2 or probs.shape[0] == 0:
        return []

    allow = {a.strip().lower() for a in prompt_allowlist if a.strip()}
    merge_gap_frames = int(round(merge_gap_s / frame_dt)) if frame_dt > 0 else 0
    active = _topk_active(probs, min_score, top_k)

    events: list[dict] = []
    for cls in np.where(active.any(axis=0))[0]:
        label = labels[cls] if cls < len(labels) else str(cls)
        if exclude_speech and is_speech_label(label):
            continue
        column = active[:, cls]
        for run_start, run_end in _runs(column, merge_gap_frames):
            start = round(run_start * frame_dt, 3)
            end = round(run_end * frame_dt, 3)
            if end - start < min_duration_s:
                continue
            score = round(float(probs[run_start:run_end, cls].max()), 3)
            prompt_relevant = (not allow) or (label.lower() in allow)
            events.append(
                {
                    "kind": "sound",
                    "start": start,
                    "end": end,
                    "label": label,
                    "index": int(cls),
                    "score": score,
                    "prompt_relevant": prompt_relevant,
                }
            )

    events.sort(key=lambda e: (e["start"], -e["score"]))
    return events


def merge_sound_events(events: list[dict], merge_gap_s: float) -> list[dict]:
    """Merge same-label events separated by small gaps (including window seams).

    Each label is merged on its own: other labels starting in between (singing inside
    music) do not keep two pieces of the same sound apart.
    """
    if not events:
        return []
    if merge_gap_s <= 0:
        return sorted(events, key=lambda e: (e["start"], -e["score"]))

    merged: list[dict] = []
    last: dict[str, int] = {}  # label -> position of its latest event in ``merged``
    for ev in sorted(events, key=lambda e: e["start"]):
        at = last.get(ev["label"])
        prev = merged[at] if at is not None else None
        if prev is not None and ev["start"] - prev["end"] <= merge_gap_s:
            merged[at] = {
                **prev,
                "end": max(prev["end"], ev["end"]),
                "score": max(prev["score"], ev["score"]),
                "prompt_relevant": prev.get("prompt_relevant", True)
                or ev.get("prompt_relevant", True),
            }
        else:
            last[ev["label"]] = len(merged)
            merged.append(ev)
    merged.sort(key=lambda e: (e["start"], -e["score"]))
    return merged


def peak_labels_from_framewise(
    probs: np.ndarray,
    frame_dt: float,
    labels: Sequence[str],
    *,
    top_n: int,
) -> list[dict]:
    """Top-``top_n`` AudioSet classes by peak framewise probability over the clip.

    Unfiltered diagnostic view (ignores ``min_score`` / ``top_k`` / duration /
    speech gates) so callers can see what the model scored — e.g. how confident
    the model was about ``Laughter`` even when it fell below the live thresholds.

    @returns ``{label, index, score, at}`` rows sorted by descending score,
      where ``at`` is the timestamp (s) of the peak frame.
    """
    if top_n <= 0 or probs.ndim != 2 or probs.shape[0] == 0:
        return []
    peak = probs.max(axis=0)
    peak_frame = probs.argmax(axis=0)
    order = np.argsort(-peak)[:top_n]
    out: list[dict] = []
    for cls in order:
        label = labels[cls] if cls < len(labels) else str(cls)
        out.append(
            {
                "label": label,
                "index": int(cls),
                "score": round(float(peak[cls]), 3),
                "at": round(float(peak_frame[cls] * frame_dt), 3),
            }
        )
    return out


@dataclass(frozen=True)
class AedWindowJob:
    """One inference window over the AED timeline (sample indices)."""

    index: int
    start: int
    end: int
    total_samples: int


def plan_aed_windows(
    total_samples: int,
    *,
    window_samples: int,
    overlap_samples: int,
    min_tail_samples: int,
) -> list[AedWindowJob]:
    """Split a waveform into overlapping AED inference windows."""
    if total_samples <= 0:
        return []

    if window_samples <= 0 or total_samples <= window_samples:
        return [AedWindowJob(index=0, start=0, end=total_samples, total_samples=total_samples)]

    overlap = max(overlap_samples, 0)
    overlap = min(overlap, window_samples - 1)
    step = window_samples - overlap

    jobs: list[AedWindowJob] = []
    start = 0
    index = 0
    while start < total_samples:
        end = min(start + window_samples, total_samples)
        if 0 < total_samples - end < min_tail_samples:
            end = total_samples
        jobs.append(AedWindowJob(index=index, start=start, end=end, total_samples=total_samples))
        if end >= total_samples:
            break
        start += step
        index += 1

    return jobs


def trim_window_framewise_probs(
    probs: np.ndarray,
    segment_samples: int,
    *,
    start_sample: int,
    end_sample: int,
    total_samples: int,
    overlap_half_samples: int,
    sample_rate: int,
) -> tuple[np.ndarray, float, float]:
    """Trim overlap margins from framewise probs and return global timing metadata."""
    frames = probs.shape[0]
    ratio = frames / segment_samples if segment_samples > 0 else 0.0
    half = overlap_half_samples
    left_trim = 0 if start_sample == 0 else int(round(half * ratio))
    right_trim = 0 if end_sample >= total_samples else int(round(half * ratio))
    if left_trim + right_trim < frames:
        probs = probs[left_trim : frames - right_trim]

    kept_samples = segment_samples
    if left_trim + right_trim < frames and ratio > 0:
        kept_samples = max(int(round((frames - left_trim - right_trim) / ratio)), 0)

    segment_duration_s = kept_samples / sample_rate if sample_rate > 0 else 0.0
    offset_s = (
        (start_sample + (left_trim / ratio if ratio > 0 else 0)) / sample_rate
        if sample_rate > 0
        else 0.0
    )
    return probs, segment_duration_s, offset_s


def merge_debug_peaks(peaks_list: Sequence[dict[int, dict]]) -> dict[int, dict]:
    """Keep the highest-scoring peak per AudioSet class across windows."""
    merged: dict[int, dict] = {}
    for peaks in peaks_list:
        for cls, row in peaks.items():
            current = merged.get(cls)
            if current is None or row["score"] > current["score"]:
                merged[cls] = row
    return merged
