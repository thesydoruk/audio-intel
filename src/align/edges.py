"""Word edges next to a pause: where the sound of the word starts and stops.

A CTC model says in which frame each character is emitted, not where its sound begins
and ends. A word therefore starts at the frame of its first character and ends where
the word delimiter after it is emitted (the last word of a segment: one frame after
its last character). Next to a pause both edges fall inside the word's sound: on game
voice takes the last word ended 0.1 s or more before the voice did in one take of
five, and a clip cut at the segment's bounds lost the start or the tail of a word.

Here an edge is moved outwards over the frames that still hold the word's sound: a
word ends where the level has fallen :data:`DEPTH_DB` below the word's loudest frame,
and starts where it rises above that. The edge never passes the neighbouring word and
never moves inwards. In running speech the level does not fall between two words, so a
word ends where the next one starts.

An edge moves only to a boundary that was found. When the sound goes on for longer
than :data:`MAX_FORWARD_S` after a word (:data:`MAX_BACK_S` before it) and no other
word is there, it is not this word's sound alone: speech the recogniser left out, a
laugh, music. The edge then stays where the CTC model put it, so a clip cut at a
segment's bounds does not take in speech that is not in its text.

In noise the threshold is kept :data:`ABOVE_FLOOR_DB` above the floor of the window (a
low percentile of its frame levels): the more noise, the less an edge moves, and with
the noise as loud as the fading voice the edges stay where the CTC model put them. A
window without a quiet stretch has no floor to speak of, and nothing moves in it. The
threshold is also kept within :data:`WINDOW_DEPTH_DB` of the loudest frame of the
window: after a word much quieter than the speech around it, 30 dB under its own level
is a breath, not the word.

NumPy only, so the module is tested without torch.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Length of a level frame.
FRAME_S = 0.01
#: A word's sound lasts while the level is within this many dB of its loudest frame.
DEPTH_DB = 30.0
#: ... within this many dB of the loudest frame of the window (a quiet word's edge does
#: not run along the breath after it),
WINDOW_DEPTH_DB = 45.0
#: ... and at least this many dB above the floor of the window.
ABOVE_FLOOR_DB = 6.0
#: Percentile of a window's frame levels taken as its floor.
FLOOR_PERCENTILE = 5.0
#: Quieter frames in a row that do not end the sound yet (the closure of a stop consonant).
DIP_FRAMES = 3
#: How far after a word its sound is followed, in seconds (the last sound of a phrase is drawn out).
MAX_FORWARD_S = 0.5
#: How far before a word its sound is followed, in seconds.
MAX_BACK_S = 0.3

_SILENCE_DB = -120.0


@dataclass(frozen=True)
class LevelWindow:
    """Frame levels (dB) of a stretch of audio that starts ``offset_s`` into the file."""

    offset_s: float
    levels: np.ndarray
    floor_db: float
    peak_db: float = 0.0

    @classmethod
    def of(cls, audio: Any, *, offset_s: float = 0.0, sample_rate: int = 16000) -> LevelWindow:
        """Levels of a mono waveform (NumPy array or anything ``np.asarray`` takes)."""
        pcm = np.asarray(audio, dtype=np.float32).reshape(-1)
        size = max(1, int(round(sample_rate * FRAME_S)))
        count = len(pcm) // size
        if count == 0:
            return cls(offset_s, np.zeros(0, dtype=np.float32), _SILENCE_DB, _SILENCE_DB)
        power = np.square(pcm[: count * size]).reshape(count, size).mean(axis=1)
        return cls.from_levels((10.0 * np.log10(power + 1e-12)).astype(np.float32), offset_s)

    @classmethod
    def from_levels(cls, levels: np.ndarray, offset_s: float = 0.0) -> LevelWindow:
        """A window over frame levels that are already computed."""
        floor = float(np.percentile(levels, FLOOR_PERCENTILE))
        return cls(offset_s, levels, floor, float(levels.max()))

    def frame(self, time_s: float) -> int:
        """Index of the frame that starts at ``time_s`` (rounded to the frame grid)."""
        return int(round((time_s - self.offset_s) / FRAME_S))

    def time(self, frame: int) -> float:
        return self.offset_s + frame * FRAME_S

    def threshold(self, start_s: float, end_s: float) -> float:
        """Level above which a frame still belongs to the word spoken in ``[start_s, end_s]``."""
        # Every frame the word touches counts towards its loudest one.
        first = int(math.floor((start_s - self.offset_s) / FRAME_S + 1e-6))
        first = min(max(first, 0), len(self.levels) - 1)
        last = int(math.ceil((end_s - self.offset_s) / FRAME_S - 1e-6))
        last = min(max(last, first + 1), len(self.levels))
        peak = float(self.levels[first:last].max())
        return max(peak - DEPTH_DB, self.peak_db - WINDOW_DEPTH_DB, self.floor_db + ABOVE_FLOOR_DB)

    def sound_end(self, end_s: float, limit_s: float, threshold: float) -> float:
        """``end_s`` moved forward to where the sound stops, at most to ``limit_s``.

        Unchanged when the sound goes on past :data:`MAX_FORWARD_S` with nothing to bound it.
        """
        frame = self.frame(end_s)
        reach = self.frame(end_s + MAX_FORWARD_S)
        stop = min(len(self.levels), reach)
        if math.isfinite(limit_s):
            stop = min(stop, self.frame(limit_s))
        last, quiet = frame, 0
        while 0 <= frame < stop and quiet <= DIP_FRAMES:
            if self.levels[frame] >= threshold:
                last, quiet = frame + 1, 0
            else:
                quiet += 1
            frame += 1
        if quiet == 0 and last == stop == reach:
            return end_s
        return max(end_s, min(self.time(last), limit_s))

    def sound_start(self, start_s: float, limit_s: float, threshold: float) -> float:
        """``start_s`` moved back to where the sound begins, at most to ``limit_s``.

        Unchanged when the sound goes on past :data:`MAX_BACK_S` with nothing to bound it.
        """
        frame = min(self.frame(start_s), len(self.levels)) - 1
        reach = self.frame(start_s - MAX_BACK_S)
        stop = max(0, reach)
        if math.isfinite(limit_s):
            stop = max(stop, self.frame(limit_s))
        first, quiet = frame + 1, 0
        while frame >= stop and quiet <= DIP_FRAMES:
            if self.levels[frame] >= threshold:
                first, quiet = frame, 0
            else:
                quiet += 1
            frame -= 1
        if quiet == 0 and first == stop == reach and stop > 0:
            return start_s
        return min(start_s, max(self.time(first), limit_s))


def settle_word_edges(
    segments: Sequence[dict],
    windows: Sequence[LevelWindow | None],
) -> list[dict]:
    """Copies of ``segments`` with word edges moved to where the sound starts and stops.

    ``windows[i]`` holds the levels of the audio segment ``i`` was aligned on; ``None``
    leaves that segment as it is. A segment without timed words is left as it is too,
    and its own start and end bound its neighbours. The start and end of a segment
    follow its first and last word.
    """
    # Everything that occupies time, in order: a word, or a whole segment without words.
    spans: list[list[Any]] = []  # [start, end, segment index, word index or None]
    out: list[dict] = []
    for index, segment in enumerate(segments):
        words = segment.get("words")
        timed = bool(words) and all("start" in word and "end" in word for word in words)
        if not timed or segment.get("kind", "speech") != "speech":
            out.append(segment)
            if segment.get("kind", "speech") == "speech":
                spans.append([float(segment["start"]), float(segment["end"]), index, None])
            continue
        out.append({**segment, "words": [dict(word) for word in words]})
        for at, word in enumerate(words):
            spans.append([float(word["start"]), float(word["end"]), index, at])
    spans.sort(key=lambda span: (span[0], span[1]))

    thresholds: list[float | None] = []
    for start, end, index, at in spans:
        window = windows[index] if at is not None else None
        usable = window is not None and len(window.levels) > 0
        thresholds.append(window.threshold(start, end) if usable else None)

    for position, span in enumerate(spans):
        threshold = thresholds[position]
        if threshold is None:
            continue
        window = windows[span[2]]
        limit = spans[position + 1][0] if position + 1 < len(spans) else float("inf")
        span[1] = window.sound_end(span[1], max(limit, span[1]), threshold)  # type: ignore[union-attr]
    for position, span in enumerate(spans):
        threshold = thresholds[position]
        if threshold is None:
            continue
        window = windows[span[2]]
        limit = spans[position - 1][1] if position else float("-inf")
        span[0] = window.sound_start(span[0], min(limit, span[0]), threshold)  # type: ignore[union-attr]

    for start, end, index, at in spans:
        if at is None:
            continue
        word = out[index]["words"][at]
        word["start"], word["end"] = round(start, 3), round(end, 3)
    for index, segment in enumerate(out):
        if segment is segments[index]:
            continue
        segment["start"] = segment["words"][0]["start"]
        segment["end"] = segment["words"][-1]["end"]
    return out
