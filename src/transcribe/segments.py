"""Build and convert speech segments from faster-whisper output.

Maps raw faster-whisper segments into :class:`~audio_intel.types.SpeechSegment`,
serializes them for the HTTP timeline, and merges CTC-aligned words back in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from audio_intel.quality.normalization import normalize_segment_text
from audio_intel.types import SpeechSegment, Word

# place_words_in_speech: the least time a moved word is given before the word in place
# has to share its own.
_MIN_WORD_S = 0.05


def logprob_to_confidence(logprob: float | None) -> float:
    """Convert Whisper avg log-probability to a 0–1 confidence score."""
    if logprob is None:
        return 0.0
    return round(min(max(math.exp(logprob), 0.0), 1.0), 3)


def confidence_to_logprob(confidence: float | None) -> float:
    """Inverse of :func:`logprob_to_confidence` for timeline dict round-trips."""
    if confidence is None or confidence <= 0:
        return -0.5
    return math.log(max(min(confidence, 1.0), 1e-6))


def segment_from_whisper(
    seg: Any,
    *,
    seg_id: int,
    time_offset: float = 0.0,
    language: str | None = None,
    language_probability: float | None = None,
    normalize_text: bool = True,
) -> SpeechSegment:
    """Map one faster-whisper segment to a :class:`~audio_intel.types.SpeechSegment`."""
    raw_text = seg.text.strip()
    text = normalize_segment_text(raw_text) if normalize_text else raw_text
    words: list[Word] = []
    if seg.words:
        for word in seg.words:
            if not word.word:
                continue
            words.append(
                Word(
                    word=word.word.strip(),
                    start=round(float(word.start) + time_offset, 3),
                    end=round(float(word.end) + time_offset, 3),
                    probability=float(getattr(word, "probability", 0.0)),
                )
            )

    start = round(float(seg.start) + time_offset, 3)
    end = round(float(seg.end) + time_offset, 3)
    if words:
        start = words[0].start
        end = words[-1].end

    logprob = float(getattr(seg, "avg_logprob", -0.5))
    return SpeechSegment(
        id=seg_id,
        start=start,
        end=end,
        text=text,
        avg_logprob=logprob,
        no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0)),
        compression_ratio=float(getattr(seg, "compression_ratio", 1.0)),
        words=words,
        language=language,
        language_probability=language_probability,
        confidence=logprob_to_confidence(logprob),
    )


def speech_segment_to_timeline_dict(seg: SpeechSegment) -> dict[str, Any]:
    """Serialize a speech segment for the HTTP timeline (speech + sound events)."""
    payload: dict[str, Any] = {
        "kind": "speech",
        "start": seg.start,
        "end": seg.end,
        "text": seg.text,
        "confidence": seg.confidence,
        "avg_logprob": seg.avg_logprob,
        "no_speech_prob": seg.no_speech_prob,
        "compression_ratio": seg.compression_ratio,
    }
    if seg.language:
        payload["language"] = seg.language
    if seg.speaker_id:
        payload["speaker_id"] = seg.speaker_id
    if seg.words:
        payload["words"] = [
            {
                "word": word.word,
                "start": word.start,
                "end": word.end,
                **({"probability": round(word.probability, 3)} if word.probability else {}),
            }
            for word in seg.words
        ]
    if seg.alignment_failed:
        payload["alignment_failed"] = True
    return payload


def place_words_in_speech(
    seg: dict[str, Any],
    spans: Sequence[tuple[float, float]],
    *,
    tolerance_s: float = 0.0,
) -> dict[str, Any]:
    """Move the words Whisper timed outside the speech back to the speech they belong to.

    Only for audio whose speech spans are known for certain (a speaker track of a
    separation: digital silence outside the speaker's turns). Whisper takes word times
    from its attention, and next to a long silence it can time the first words of a
    line seconds early, inside the silence; the segment, which runs from its first
    word to its last, then covers mostly silence and reads as a hallucination.

    A word is in speech when it touches a span widened by ``tolerance_s`` (a track
    holds each turn with a little audio around it). Words before the first word in
    speech are spread from the start of that word's span to the word; words after the
    last one in speech from that word to the end of its span. A first word that only
    reaches into its span from far before it is cut at the widened span's edge, and so
    is a last word that runs on after its span. A segment with no word in speech is
    returned as it is, and so is one with nothing to move.
    """
    words = seg.get("words")
    if not words or not spans:
        return seg
    widened = [(float(start) - tolerance_s, float(end) + tolerance_s) for start, end in spans]

    def homes(word: dict[str, Any]) -> list[int]:
        return [
            index
            for index, (start, end) in enumerate(widened)
            if float(word["end"]) > start and float(word["start"]) < end
        ]

    found = [homes(word) for word in words]
    placed = [index for index, spans_of_word in enumerate(found) if spans_of_word]
    if not placed:
        return seg

    first, last = placed[0], placed[-1]
    moved = [dict(word) for word in words]
    if first > 0:
        stray, kept = moved[:first], moved[first]
        low = float(spans[found[first][0]][0])
        high = max(low, float(kept["start"]))
        if high - low < _MIN_WORD_S * len(stray):
            # No room in front of the word in place: it shares its own time with them.
            stray, high = [*stray, kept], max(high, float(kept["end"]))
        _spread_words(stray, low, high)
    elif len(found[0]) == 1:
        moved[0]["start"] = round(max(float(moved[0]["start"]), widened[found[0][0]][0]), 3)
    if last < len(words) - 1:
        stray, kept = moved[last + 1 :], moved[last]
        high = float(spans[found[last][-1]][1])
        low = min(high, float(kept["end"]))
        if high - low < _MIN_WORD_S * len(stray):
            stray, low = [kept, *stray], min(low, float(kept["start"]))
        _spread_words(stray, low, high)
    elif len(found[-1]) == 1:
        moved[-1]["end"] = round(min(float(moved[-1]["end"]), widened[found[-1][0]][1]), 3)
    if moved == words:
        return seg
    return {**seg, "words": moved, "start": moved[0]["start"], "end": moved[-1]["end"]}


def _spread_words(words: list[dict[str, Any]], low: float, high: float) -> None:
    """Lay ``words`` evenly over ``[low, high]``, in their order."""
    step = (high - low) / len(words)
    for index, word in enumerate(words):
        word["start"] = round(low + step * index, 3)
        word["end"] = round(low + step * (index + 1), 3)


def speech_dicts_to_segments(speech_segments: list[dict]) -> list[SpeechSegment]:
    """Rebuild typed segments from HTTP timeline dicts (``kind: speech`` only)."""
    speech_index = 0
    segments: list[SpeechSegment] = []
    for item in speech_segments:
        if item.get("kind") != "speech":
            continue
        confidence = item.get("confidence")
        words = [
            Word(
                word=str(word["word"]),
                start=float(word["start"]),
                end=float(word["end"]),
                probability=float(word.get("probability", 0.0)),
            )
            for word in item.get("words") or []
            if word.get("word")
        ]
        segments.append(
            SpeechSegment(
                id=speech_index,
                start=float(item["start"]),
                end=float(item["end"]),
                text=str(item["text"]),
                avg_logprob=float(item.get("avg_logprob", confidence_to_logprob(confidence))),
                no_speech_prob=float(item.get("no_speech_prob", 0.0)),
                compression_ratio=float(item.get("compression_ratio", 1.0)),
                words=words,
                language=item.get("language"),
                confidence=confidence,
                speaker_id=item.get("speaker_id"),
                alignment_failed=bool(item.get("alignment_failed", False)),
            )
        )
        speech_index += 1
    return segments


def apply_aligned_segments(
    original: list[dict],
    aligned: list[SpeechSegment],
) -> tuple[list[dict], int]:
    """Merge CTC-aligned words back into HTTP timeline dicts."""
    failed_count = 0
    updated: list[dict] = []
    speech_index = 0

    for item in original:
        if item.get("kind") != "speech":
            updated.append(item)
            continue

        if speech_index >= len(aligned):
            updated.append({**item, "alignment_failed": True})
            failed_count += 1
            continue

        merged = speech_segment_to_timeline_dict(aligned[speech_index])
        merged["alignment_failed"] = aligned[speech_index].alignment_failed
        merged["speaker_id"] = item.get("speaker_id") or merged.get("speaker_id")
        if aligned[speech_index].alignment_failed:
            failed_count += 1
        updated.append(merged)
        speech_index += 1

    return updated, failed_count


def overall_confidence(segments: list[dict]) -> float:
    """Duration-weighted mean confidence across speech timeline entries."""
    total_weight = 0.0
    acc = 0.0
    for seg in segments:
        if seg.get("kind") != "speech":
            continue
        weight = max(float(seg["end"]) - float(seg["start"]), 1e-3)
        confidence = seg.get("confidence")
        if confidence is None:
            logprob = seg.get("avg_logprob")
            confidence = logprob_to_confidence(float(logprob)) if logprob is not None else 0.0
        acc += float(confidence) * weight
        total_weight += weight
    return round(acc / total_weight, 3) if total_weight > 0 else 0.0
