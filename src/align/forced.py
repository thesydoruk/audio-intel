"""CTC forced alignment of one segment: the algorithm of ``whisperx.align`` without pandas.

WhisperX turns the frame-wise character probabilities of a wav2vec2 model into word
times in three steps: a trellis over (frame, character), a backtrack through it, and a
grouping of the aligned characters into words and sentences. Its grouping builds a
pandas table per segment and filters it once per sentence and once per word, which
costs tens of milliseconds for a short line and holds the interpreter lock for all of
it. This module does the same steps on NumPy arrays and plain lists: about a
millisecond for a short line. The trellis and the grouping give what WhisperX gives;
the backtrack differs on purpose (see :func:`backtrack`).

Everything here is CPU work on the emission matrix a caller already has, so the module
needs neither torch nor WhisperX and is tested without them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Languages written without spaces: each character is a word of its own.
LANGUAGES_WITHOUT_SPACES = ("ja", "zh")

_NAN = float("nan")


@dataclass(frozen=True)
class CharSpan:
    """One aligned character: frames ``[start, end)`` and its mean frame probability."""

    start: int
    end: int
    score: float


def clean_characters(
    text: str, dictionary: dict[str, int], *, spaces: bool
) -> tuple[list[str], list[int]]:
    """Characters of ``text`` to align and their positions in it.

    Leading and trailing whitespace is left out and a space becomes ``|``, the word
    boundary of wav2vec2 vocabularies. A character the model does not know (a digit,
    a symbol) stays in and is aligned against a wildcard column.
    """
    num_leading = len(text) - len(text.lstrip())
    num_trailing = len(text) - len(text.rstrip())
    chars: list[str] = []
    positions: list[int] = []
    for index, char in enumerate(text):
        if index < num_leading or index > len(text) - num_trailing - 1:
            continue
        char = char.lower()
        if spaces:
            char = char.replace(" ", "|")
        if char in dictionary or char not in (" ", "|"):
            chars.append(char)
            positions.append(index)
    return chars, positions


def blank_token(dictionary: dict[str, int]) -> int:
    """Index of the CTC blank: the last ``[pad]`` / ``<pad>`` entry, else 0."""
    blank = 0
    for char, code in dictionary.items():
        if char in ("[pad]", "<pad>"):
            blank = code
    return blank


def tokens_with_wildcard(
    emission: np.ndarray, chars: Sequence[str], dictionary: dict[str, int], blank: int
) -> tuple[np.ndarray, list[int]]:
    """Token ids of ``chars``; unknown ones point at an added wildcard column.

    The wildcard column holds, per frame, the best score among the non-blank symbols.
    """
    if all(char in dictionary for char in chars):
        return emission, [dictionary[char] for char in chars]
    keep = np.ones(emission.shape[1], dtype=bool)
    keep[blank] = False
    wildcard = emission[:, keep].max(axis=1)
    emission = np.concatenate([emission, wildcard[:, None]], axis=1)
    wildcard_id = emission.shape[1] - 1
    return emission, [dictionary.get(char, wildcard_id) for char in chars]


def build_trellis(emission: np.ndarray, tokens: Sequence[int], blank: int = 0) -> np.ndarray:
    """Best cumulative log-probability of having emitted ``j`` tokens after ``t`` frames."""
    num_frames = emission.shape[0]
    num_tokens = len(tokens)
    trellis = np.empty((num_frames + 1, num_tokens + 1), dtype=np.float32)
    trellis[0, 0] = 0
    trellis[1:, 0] = np.cumsum(emission[:, blank], dtype=np.float32)
    trellis[0, -num_tokens:] = -np.inf
    trellis[-num_tokens:, 0] = np.inf
    stay = emission[:, blank]
    change = emission[:, list(tokens)]
    for t in range(num_frames):
        row = trellis[t]
        np.maximum(row[1:] + stay[t], row[:-1] + change[t], out=trellis[t + 1, 1:])
    return trellis


def backtrack(
    trellis: np.ndarray, emission: np.ndarray, tokens: Sequence[int], blank: int = 0
) -> list[tuple[int, int, float]] | None:
    """The best path as ``(token index, frame, probability)``; ``None`` when there is none.

    The path is the best one over all the frames of the window. WhisperX starts at the
    frame where the score of "every token emitted" is highest instead; that compares
    paths of different length by their summed log-probability, so a path that stops
    early is not charged for the frames after it, and the words after a pause get
    packed in front of the pause. Only the end of the last token is chosen the
    WhisperX way: where the score after its frame peaks, so that a silence at the end
    of the window is not counted into the last word.
    """
    last = trellis.shape[1] - 1
    j = last
    last_frame = 0
    path: list[tuple[int, int, float]] = []
    for t in range(trellis.shape[0] - 1, 0, -1):
        token = tokens[j - 1]
        stayed = trellis[t - 1, j] + emission[t - 1, blank]
        changed = trellis[t - 1, j - 1] + emission[t - 1, token]
        moved = bool(changed > stayed)
        prob = math.exp(float(emission[t - 1, token if moved else blank]))
        path.append((j - 1, t - 1, prob))
        if moved:
            if j == last:
                last_frame = t - 1
            j -= 1
            if j == 0:
                break
    else:
        return None
    path.reverse()
    stop = last_frame + 1 + int(np.argmax(trellis[last_frame + 1 :, last]))
    return [step for step in path if step[1] < stop]


def merge_repeats(path: Sequence[tuple[int, int, float]]) -> list[CharSpan]:
    """Collapse the frames of each token into one span, in token order."""
    spans: list[CharSpan] = []
    i1 = i2 = 0
    while i1 < len(path):
        while i2 < len(path) and path[i1][0] == path[i2][0]:
            i2 += 1
        score = sum(path[k][2] for k in range(i1, i2)) / (i2 - i1)
        spans.append(CharSpan(path[i1][1], path[i2 - 1][1] + 1, score))
        i1 = i2
    return spans


def _nan_min(values: Sequence[float | None]) -> float:
    known = [v for v in values if v is not None]
    return min(known) if known else _NAN


def _nan_max(values: Sequence[float | None]) -> float:
    known = [v for v in values if v is not None]
    return max(known) if known else _NAN


def fill_gaps(values: Sequence[float], method: str = "nearest") -> list[float]:
    """Replace NaNs the way ``whisperx.utils.interpolate_nans`` does.

    With two or more known values the gaps between them are interpolated (``nearest``
    takes the closer neighbour, the earlier one on a tie; ``linear`` a straight line);
    what is still unknown takes the last known value before it, then the first after.
    """
    out = [float(v) for v in values]
    known = [i for i, v in enumerate(out) if not math.isnan(v)]
    if len(known) > 1:
        for left, right in zip(known, known[1:], strict=False):
            for i in range(left + 1, right):
                if method == "linear":
                    share = (i - left) / (right - left)
                    out[i] = out[left] + (out[right] - out[left]) * share
                else:
                    out[i] = out[left] if i - left <= right - i else out[right]
    last = _NAN
    for i, value in enumerate(out):
        if math.isnan(value):
            out[i] = last
        else:
            last = value
    last = _NAN
    for i in range(len(out) - 1, -1, -1):
        if math.isnan(out[i]):
            out[i] = last
        else:
            last = out[i]
    return out


def sentences_from_characters(
    text: str,
    positions: Sequence[int],
    spans: Sequence[CharSpan],
    sentence_spans: Sequence[tuple[int, int]],
    *,
    offset_s: float,
    frame_s: float,
    spaces: bool,
    interpolate_method: str = "nearest",
) -> list[dict]:
    """Sentences of one segment with their words, each with ``start`` / ``end`` / ``score``.

    ``positions[k]`` is the index in ``text`` of the character ``spans[k]`` aligned;
    ``sentence_spans`` are the ``(start, end)`` character offsets of its sentences.
    Sentences that end up with the same times are merged, as WhisperX does, and the
    result is ordered by start time.
    """
    starts: list[float | None] = [None] * len(text)
    ends: list[float | None] = [None] * len(text)
    scores: list[float | None] = [None] * len(text)
    for position, span in zip(positions, spans, strict=True):
        starts[position] = round(span.start * frame_s + offset_s, 3)
        ends[position] = round(span.end * frame_s + offset_s, 3)
        scores[position] = round(span.score, 3)

    # A space belongs to the word after it; without spaces every character is a word.
    word_of: list[int] = []
    word_index = 0
    for index in range(len(text)):
        word_of.append(word_index)
        if not spaces or index == len(text) - 1 or text[index + 1] == " ":
            word_index += 1

    sentences: list[dict] = []
    for sent_start, sent_end in sentence_spans:
        # Inclusive of the character at ``sent_end`` (normally the space after it).
        rows = range(max(sent_start, 0), min(sent_end, len(text) - 1) + 1)
        words: list[dict] = []
        seen: list[int] = []
        for index in rows:
            if word_of[index] not in seen:
                seen.append(word_of[index])
        for word in seen:
            word_rows = [index for index in rows if word_of[index] == word]
            word_text = "".join(text[index] for index in word_rows).strip()
            if not word_text:
                continue
            word_rows = [index for index in word_rows if text[index] != " "]
            word_scores = [scores[index] for index in word_rows if scores[index] is not None]
            entry: dict = {"word": word_text}
            word_start = _nan_min([starts[index] for index in word_rows])
            word_end = _nan_max([ends[index] for index in word_rows])
            if not math.isnan(word_start):
                entry["start"] = word_start
            if not math.isnan(word_end):
                entry["end"] = word_end
            if word_scores:
                entry["score"] = round(sum(word_scores) / len(word_scores), 3)
            words.append(entry)

        if words:
            word_starts = [w.get("start", _NAN) for w in words]
            missing = [math.isnan(v) for v in word_starts]
            if any(missing) and not all(missing):
                word_starts = fill_gaps(word_starts, interpolate_method)
                word_ends = fill_gaps([w.get("end", _NAN) for w in words], interpolate_method)
                for word, start, end in zip(words, word_starts, word_ends, strict=True):
                    if "start" not in word and not math.isnan(start):
                        word["start"] = start
                    if "end" not in word and not math.isnan(end):
                        word["end"] = end

        sentences.append(
            {
                "text": text[sent_start:sent_end],
                "start": _nan_min([starts[index] for index in rows]),
                "end": _nan_max([ends[index] for index in rows if text[index] != " "]),
                "words": words,
            }
        )

    if not sentences:
        return []
    for key in ("start", "end"):
        filled = fill_gaps([sentence[key] for sentence in sentences], interpolate_method)
        for sentence, value in zip(sentences, filled, strict=True):
            sentence[key] = value

    merged: dict[tuple[float, float], dict] = {}
    for sentence in sentences:
        key = (sentence["start"], sentence["end"])
        if math.isnan(key[0]) or math.isnan(key[1]):
            continue
        if key in merged:
            joiner = " " if spaces else ""
            merged[key]["text"] = merged[key]["text"] + joiner + sentence["text"]
            merged[key]["words"] = merged[key]["words"] + sentence["words"]
        else:
            merged[key] = dict(sentence)
    return [merged[key] for key in sorted(merged)]


def align_segment(
    emission: np.ndarray,
    text: str,
    dictionary: dict[str, int],
    sentence_spans: Sequence[tuple[int, int]],
    *,
    start_s: float,
    end_s: float,
    language: str,
    interpolate_method: str = "nearest",
) -> list[dict] | None:
    """Word-timed sentences of ``text`` over ``[start_s, end_s]``; ``None`` when unalignable.

    ``emission`` is the ``[frames, symbols]`` log-probability matrix of the alignment
    model for exactly that stretch of audio.
    """
    spaces = language not in LANGUAGES_WITHOUT_SPACES
    chars, positions = clean_characters(text, dictionary, spaces=spaces)
    if not chars:
        return None
    blank = blank_token(dictionary)
    emission = np.asarray(emission, dtype=np.float32)
    emission, tokens = tokens_with_wildcard(emission, chars, dictionary, blank)
    trellis = build_trellis(emission, tokens, blank)
    path = backtrack(trellis, emission, tokens, blank)
    if path is None:
        return None
    return sentences_from_characters(
        text,
        positions,
        merge_repeats(path),
        sentence_spans,
        offset_s=start_s,
        frame_s=(end_s - start_s) / (trellis.shape[0] - 1),
        spaces=spaces,
        interpolate_method=interpolate_method,
    )


def join_sentences(
    text: str, sentences: Sequence[dict] | None, *, start_s: float, end_s: float
) -> dict:
    """One aligned segment for one transcribed segment, whatever its sentence count.

    The sentence split only groups the characters while their times are worked out; a
    caller that hands in one segment gets one back, with the words of all its
    sentences in order. Taking the sentences as segments of their own would shift
    every later segment of the transcript by one and drop the tail. A segment that
    could not be aligned keeps ``start_s`` / ``end_s`` and has no words.
    """
    words = [word for sentence in sentences or () for word in sentence["words"]]
    timed = [word for word in words if "start" in word and "end" in word]
    if not timed:
        return {"text": text, "start": start_s, "end": end_s, "words": []}
    return {
        "text": text,
        "start": min(word["start"] for word in timed),
        "end": max(word["end"] for word in timed),
        "words": words,
    }
