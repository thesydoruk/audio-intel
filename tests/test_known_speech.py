"""Transcription of audio whose speech spans the caller already knows (separated tracks)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.config import load_config  # noqa: E402
from audio_intel.transcribe.hallucination import HallucinationConfig, filter_segments  # noqa: E402
from audio_intel.transcribe.segments import place_words_in_speech  # noqa: E402
from audio_intel.vad.pipeline import VadPipeline, regions_from_spans  # noqa: E402

CFG = HallucinationConfig(
    min_speech_coverage=0.3, max_no_speech_prob=0.8, max_no_speech_span_s=1.0, overrun_s=0.5
)

# A boy's track of a commercial: his turns, silence between them.
TURNS = ((6.02, 7.09), (12.96, 13.99), (17.72, 18.94), (27.09, 28.79))


def seg(*words: tuple[str, float, float]) -> dict:
    return {
        "kind": "speech",
        "start": words[0][1],
        "end": words[-1][2],
        "text": " ".join(w for w, _, _ in words),
        "no_speech_prob": 0.13,
        "words": [{"word": w, "start": s, "end": e, "probability": 0.9} for w, s, e in words],
    }


def times(segment: dict) -> list[tuple[float, float]]:
    return [(w["start"], w["end"]) for w in segment["words"]]


class PlaceWordsTests(unittest.TestCase):
    def test_a_first_word_timed_in_the_silence_comes_back_to_its_turn(self) -> None:
        # Whisper heard the reply at 17.6-19.1 s but timed "Wow," 2.7 s early.
        reply = seg(("Wow,", 14.84, 15.38), ("really?", 17.9, 18.44))
        _, dropped = filter_segments([reply], speech_spans=TURNS, audio_end=29.0, cfg=CFG)
        self.assertEqual(dropped[0]["hallucination_reason"], "no_vad_speech")

        placed = place_words_in_speech(reply, TURNS, tolerance_s=0.2)
        self.assertEqual(times(placed), [(17.72, 17.9), (17.9, 18.44)])
        self.assertEqual((placed["start"], placed["end"]), (17.72, 18.44))
        self.assertEqual(reply["words"][0]["start"], 14.84)  # the input is not changed
        kept, dropped = filter_segments([placed], speech_spans=TURNS, audio_end=29.0, cfg=CFG)
        self.assertEqual([s["text"] for s in kept], ["Wow, really?"])
        self.assertEqual(dropped, [])

    def test_last_words_timed_after_the_turn_come_back_to_it(self) -> None:
        line = seg(("Geez,", 13.0, 13.4), ("mister!", 15.2, 15.6), ("Huh.", 16.0, 16.3))
        placed = place_words_in_speech(line, TURNS, tolerance_s=0.2)
        self.assertEqual(times(placed), [(13.0, 13.4), (13.4, 13.695), (13.695, 13.99)])
        self.assertEqual(placed["end"], 13.99)

    def test_a_first_word_that_only_reaches_into_its_turn_is_cut_to_it(self) -> None:
        # "Wow," ends 0.06 s before the turn, inside the tolerance, but starts 0.74 s early.
        reply = seg(("Wow,", 16.98, 17.66), ("really?", 18.1, 18.44))
        placed = place_words_in_speech(reply, TURNS, tolerance_s=0.2)
        self.assertEqual(times(placed), [(17.52, 17.66), (18.1, 18.44)])
        self.assertEqual(placed["start"], 17.52)
        # And a last word that runs on into the silence after its turn.
        line = seg(("Geez,", 13.0, 13.4), ("mister!", 13.4, 16.0))
        placed = place_words_in_speech(line, TURNS, tolerance_s=0.2)
        self.assertEqual(times(placed), [(13.0, 13.4), (13.4, 14.19)])
        self.assertEqual(placed["end"], 14.19)
        # A word over two turns belongs to both: nothing says where to cut it.
        both = seg(("Geez,", 13.5, 17.9), ("really?", 18.1, 18.44))
        self.assertIs(place_words_in_speech(both, TURNS, tolerance_s=0.2), both)

    def test_no_room_before_the_word_in_place_and_it_shares_its_time(self) -> None:
        line = seg(("Boy,", 2.0, 2.5), ("am", 3.0, 3.2), ("I!", 6.02, 6.62))
        placed = place_words_in_speech(line, TURNS, tolerance_s=0.2)
        self.assertEqual(times(placed), [(6.02, 6.22), (6.22, 6.42), (6.42, 6.62)])

    def test_words_in_speech_and_segments_wholly_outside_it_are_left_alone(self) -> None:
        fine = seg(("Boy,", 6.1, 6.3), ("am", 6.3, 6.5), ("I!", 6.5, 6.9))
        self.assertIs(place_words_in_speech(fine, TURNS, tolerance_s=0.2), fine)
        # Within the tolerance of a turn (the track holds the turn with a pad around it).
        near = seg(("Boy,", 5.85, 6.0), ("am", 6.3, 6.5))
        self.assertIs(place_words_in_speech(near, TURNS, tolerance_s=0.2), near)
        # No word anywhere near speech: nothing says where it belongs; the filter drops it.
        ghost = seg(("Thanks", 21.0, 21.4), ("for", 21.4, 21.6), ("watching.", 21.6, 22.2))
        self.assertIs(place_words_in_speech(ghost, TURNS, tolerance_s=0.2), ghost)
        _, dropped = filter_segments([ghost], speech_spans=TURNS, audio_end=29.0, cfg=CFG)
        self.assertEqual(len(dropped), 1)
        # No word times (alignment will make them later): nothing to move.
        bare = {"kind": "speech", "start": 14.8, "end": 18.4, "text": "Wow, really?"}
        self.assertIs(place_words_in_speech(bare, TURNS), bare)


class KnownSpansTests(unittest.TestCase):
    def test_spans_become_sorted_clipped_joined_regions(self) -> None:
        regions = regions_from_spans(
            [
                (12.0, 13.0),
                (1.0, 2.0),
                (1.5, 3.0),
                (3.0, 3.5),
                (-1.0, 0.5),
                (9.0, 9.0),
                (59.5, 70.0),
            ],
            60.0,
        )
        self.assertEqual(
            [(r.start, r.end) for r in regions],
            [(0.0, 0.5), (1.0, 3.5), (12.0, 13.0), (59.5, 60.0)],
        )

    def test_chunks_are_built_from_the_spans_without_the_detector(self) -> None:
        cfg = load_config()
        pipeline = VadPipeline.from_server(cfg)
        with mock.patch.object(
            pipeline, "detect_regions", side_effect=AssertionError("the detector was asked")
        ):
            chunks = pipeline.chunks_from_spans([*TURNS, (36.06, 37.69)], 48.0, cfg)
        # One Whisper window holds the first four turns, the fifth starts a new one.
        self.assertEqual([c.speech for c in chunks], [TURNS, ((36.06, 37.69),)])
        self.assertEqual((chunks[0].start, chunks[0].end), (5.82, 28.99))
        self.assertEqual(pipeline.chunks_from_spans([], 48.0, cfg), [])
        # A turn longer than a window is cut into windows.
        long = pipeline.chunks_from_spans([(0.0, 60.0)], 60.0, cfg)
        self.assertEqual(len(long), 3)


if __name__ == "__main__":
    unittest.main()
