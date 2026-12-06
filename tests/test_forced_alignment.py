"""CTC forced alignment without pandas: the trellis, the backtrack and the word grouping."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.align.forced import (  # noqa: E402
    CharSpan,
    align_segment,
    backtrack,
    build_trellis,
    clean_characters,
    fill_gaps,
    join_sentences,
    merge_repeats,
    sentences_from_characters,
    tokens_with_wildcard,
)

DICTIONARY = {"<pad>": 0, "|": 1, "a": 2, "b": 3, "c": 4, "h": 5, "i": 6}


def _reference_trellis(emission: np.ndarray, tokens: list[int], blank: int) -> np.ndarray:
    """The recurrence written cell by cell, as in the torchaudio tutorial WhisperX follows."""
    frames, count = emission.shape[0], len(tokens)
    trellis = np.empty((frames + 1, count + 1), dtype=np.float32)
    trellis[0, 0] = 0
    total = np.float32(0)
    for t in range(frames):
        total = np.float32(total + emission[t, blank])
        trellis[t + 1, 0] = total
    trellis[0, -count:] = -np.inf
    trellis[-count:, 0] = np.inf
    for t in range(frames):
        for j in range(1, count + 1):
            stay = np.float32(trellis[t, j] + emission[t, blank])
            change = np.float32(trellis[t, j - 1] + emission[t, tokens[j - 1]])
            trellis[t + 1, j] = max(stay, change)
    return trellis


def _emission(symbols: list[int], size: int = len(DICTIONARY), peak: float = 0.9) -> np.ndarray:
    """Log-probabilities with ``peak`` on the given symbol of each frame."""
    rest = (1.0 - peak) / (size - 1)
    probs = np.full((len(symbols), size), rest, dtype=np.float32)
    for frame, symbol in enumerate(symbols):
        probs[frame, symbol] = peak
    return np.log(probs)


class TrellisTest(unittest.TestCase):
    def test_matches_the_cell_by_cell_recurrence(self) -> None:
        rng = np.random.default_rng(7)
        for frames, count in ((40, 6), (25, 12), (9, 9), (5, 8)):
            logits = rng.normal(size=(frames, 12)).astype(np.float32)
            emission = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            tokens = [int(v) for v in rng.integers(1, 12, size=count)]
            np.testing.assert_array_equal(
                build_trellis(emission, tokens, 0), _reference_trellis(emission, tokens, 0)
            )

    def test_backtrack_follows_the_peaks(self) -> None:
        # a a - b - c : one token per peak, blanks stay with the token before them
        emission = _emission([2, 2, 0, 3, 0, 4])
        tokens = [2, 3, 4]
        path = backtrack(build_trellis(emission, tokens, 0), emission, tokens, 0)
        assert path is not None
        spans = merge_repeats(path)
        self.assertEqual([(s.start, s.end) for s in spans], [(0, 3), (3, 5), (5, 6)])
        self.assertTrue(all(0.0 < s.score <= 1.0 for s in spans))

    def test_backtrack_charges_every_path_for_the_whole_window(self) -> None:
        # "a", a faint "b" right after it, a noisy pause, then the real "b" in the last
        # frame. Stopping at the faint one sums to more than the true path does, because
        # it leaves the pause and the real "b" unpaid; over the whole window it loses.
        probs = np.full((9, len(DICTIONARY)), 0.02, dtype=np.float32)
        probs[0, 2] = 0.9
        probs[1, 3], probs[1, 0] = 0.3, 0.6
        probs[2:8, 0] = 0.6
        probs[8, 3] = 0.9
        emission = np.log(probs)
        tokens = [2, 3]
        trellis = build_trellis(emission, tokens, 0)
        self.assertEqual(int(np.argmax(trellis[:, -1])), 2)  # where WhisperX would stop
        path = backtrack(trellis, emission, tokens, 0)
        assert path is not None
        self.assertEqual([(s.start, s.end) for s in merge_repeats(path)], [(0, 8), (8, 9)])

    def test_backtrack_leaves_a_trailing_silence_out_of_the_last_token(self) -> None:
        emission = _emission([2, 3, 0, 0, 0, 0, 0])
        tokens = [2, 3]
        path = backtrack(build_trellis(emission, tokens, 0), emission, tokens, 0)
        assert path is not None
        self.assertEqual([(s.start, s.end) for s in merge_repeats(path)], [(0, 1), (1, 2)])

    def test_backtrack_fails_when_there_are_more_tokens_than_frames(self) -> None:
        emission = _emission([2, 3])
        tokens = [2, 3, 4, 2]
        self.assertIsNone(backtrack(build_trellis(emission, tokens, 0), emission, tokens, 0))


class CleanCharactersTest(unittest.TestCase):
    def test_spaces_become_delimiters_and_edges_are_dropped(self) -> None:
        chars, positions = clean_characters(" Hi a ", DICTIONARY, spaces=True)
        self.assertEqual(chars, ["h", "i", "|", "a"])
        self.assertEqual(positions, [1, 2, 3, 4])

    def test_unknown_characters_stay_for_the_wildcard(self) -> None:
        chars, _positions = clean_characters("a7!", DICTIONARY, spaces=True)
        self.assertEqual(chars, ["a", "7", "!"])
        emission = _emission([2, 3, 4])
        widened, tokens = tokens_with_wildcard(emission, chars, DICTIONARY, 0)
        self.assertEqual(widened.shape[1], emission.shape[1] + 1)
        self.assertEqual(tokens, [2, widened.shape[1] - 1, widened.shape[1] - 1])
        # The wildcard column is the best non-blank score of the frame.
        np.testing.assert_allclose(widened[:, -1], emission[:, 1:].max(axis=1))

    def test_known_characters_leave_the_emission_alone(self) -> None:
        emission = _emission([2, 3])
        same, tokens = tokens_with_wildcard(emission, ["a", "b"], DICTIONARY, 0)
        self.assertIs(same, emission)
        self.assertEqual(tokens, [2, 3])


class FillGapsTest(unittest.TestCase):
    def test_nearest_takes_the_closer_neighbour_and_the_earlier_one_on_a_tie(self) -> None:
        nan = float("nan")
        self.assertEqual(fill_gaps([1.0, nan, nan, nan, 5.0]), [1.0, 1.0, 1.0, 5.0, 5.0])

    def test_edges_copy_the_nearest_known_value(self) -> None:
        nan = float("nan")
        self.assertEqual(fill_gaps([nan, 2.0, nan, 4.0, nan]), [2.0, 2.0, 2.0, 4.0, 4.0])
        self.assertEqual(fill_gaps([nan, 3.0, nan]), [3.0, 3.0, 3.0])

    def test_linear(self) -> None:
        nan = float("nan")
        self.assertEqual(fill_gaps([1.0, nan, 3.0], "linear"), [1.0, 2.0, 3.0])

    def test_nothing_known_stays_unknown(self) -> None:
        self.assertTrue(all(math.isnan(v) for v in fill_gaps([float("nan")] * 2)))


class SentencesTest(unittest.TestCase):
    def _spans(self, text: str) -> tuple[list[int], list[CharSpan]]:
        positions = [i for i, char in enumerate(text) if char != " " or 0 < i < len(text) - 1]
        return positions, [CharSpan(2 * k, 2 * k + 2, 0.5) for k in range(len(positions))]

    def test_words_take_their_characters_times(self) -> None:
        text = "ab c"
        positions, spans = self._spans(text)
        (sentence,) = sentences_from_characters(
            text, positions, spans, [(0, 4)], offset_s=10.0, frame_s=0.02, spaces=True
        )
        self.assertEqual(sentence["text"], "ab c")
        self.assertEqual([w["word"] for w in sentence["words"]], ["ab", "c"])
        # "ab" is frames 0..4; the space (frames 4..6) is not part of a word; "c" is 6..8.
        self.assertEqual(
            sentence["words"][0], {"word": "ab", "start": 10.0, "end": 10.08, "score": 0.5}
        )
        self.assertEqual(
            sentence["words"][1], {"word": "c", "start": 10.12, "end": 10.16, "score": 0.5}
        )
        self.assertEqual((sentence["start"], sentence["end"]), (10.0, 10.16))

    def test_sentences_are_split_and_ordered(self) -> None:
        text = "ab. c"
        positions, spans = self._spans(text)
        first, second = sentences_from_characters(
            text, positions, spans, [(0, 3), (4, 5)], offset_s=0.0, frame_s=0.02, spaces=True
        )
        self.assertEqual((first["text"], second["text"]), ("ab.", "c"))
        self.assertEqual([w["word"] for w in first["words"]], ["ab."])
        self.assertEqual([w["word"] for w in second["words"]], ["c"])
        self.assertLess(first["end"], second["end"])

    def test_a_language_without_spaces_has_one_word_per_character(self) -> None:
        text = "abc"
        positions, spans = (
            [0, 1, 2],
            [CharSpan(0, 1, 0.9), CharSpan(1, 3, 0.8), CharSpan(3, 4, 0.7)],
        )
        (sentence,) = sentences_from_characters(
            text, positions, spans, [(0, 3)], offset_s=0.0, frame_s=0.02, spaces=False
        )
        self.assertEqual([w["word"] for w in sentence["words"]], ["a", "b", "c"])

    def test_a_word_without_aligned_characters_borrows_its_neighbours_time(self) -> None:
        text = "a b c"
        # Only "a" and "c" were aligned.
        positions, spans = [0, 4], [CharSpan(0, 2, 0.9), CharSpan(10, 12, 0.9)]
        (sentence,) = sentences_from_characters(
            text, positions, spans, [(0, 5)], offset_s=0.0, frame_s=0.02, spaces=True
        )
        middle = sentence["words"][1]
        self.assertEqual(middle["word"], "b")
        self.assertEqual((middle["start"], middle["end"]), (0.0, 0.04))
        self.assertNotIn("score", middle)


class AlignSegmentTest(unittest.TestCase):
    def test_words_land_on_their_frames(self) -> None:
        # frames:      h  i  -  |  -  a  -  -
        emission = _emission([5, 6, 0, 1, 0, 2, 0, 0])
        sentences = align_segment(
            emission, "Hi a", DICTIONARY, [(0, 4)], start_s=1.0, end_s=1.16, language="en"
        )
        assert sentences is not None
        (sentence,) = sentences
        words = sentence["words"]
        self.assertEqual([w["word"] for w in words], ["Hi", "a"])
        self.assertEqual((words[0]["start"], words[0]["end"]), (1.0, 1.06))
        self.assertEqual(words[1]["start"], 1.1)

    def test_text_without_alignable_characters(self) -> None:
        self.assertIsNone(
            align_segment(
                _emission([0, 0]), "   ", DICTIONARY, [], start_s=0.0, end_s=1.0, language="en"
            )
        )


class JoinSentencesTest(unittest.TestCase):
    def test_a_segment_of_two_sentences_stays_one_segment(self) -> None:
        # frames:      h  i  -  |  a  -  b  -  -  -
        emission = _emission([5, 6, 0, 1, 2, 0, 3, 0, 0, 0])
        text = "Hi. Ab."
        sentences = align_segment(
            emission, text, DICTIONARY, [(0, 3), (4, 7)], start_s=2.0, end_s=2.2, language="en"
        )
        assert sentences is not None
        self.assertEqual(len(sentences), 2)

        joined = join_sentences(text, sentences, start_s=2.0, end_s=2.2)

        self.assertEqual(joined["text"], text)
        self.assertEqual([w["word"] for w in joined["words"]], ["Hi.", "Ab."])
        self.assertEqual(joined["start"], sentences[0]["words"][0]["start"])
        self.assertEqual(joined["end"], sentences[1]["words"][-1]["end"])
        self.assertGreater(joined["end"], sentences[0]["end"])

    def test_an_unaligned_segment_keeps_its_times(self) -> None:
        for sentences in (None, [], [{"text": "hm", "start": 0.0, "end": 0.0, "words": []}]):
            with self.subTest(sentences=sentences):
                self.assertEqual(
                    join_sentences("hm", sentences, start_s=1.0, end_s=2.0),
                    {"text": "hm", "start": 1.0, "end": 2.0, "words": []},
                )

    def test_a_word_without_times_stays_in_the_list(self) -> None:
        sentences = [
            {
                "text": "a 5",
                "start": 0.1,
                "end": 0.2,
                "words": [{"word": "a", "start": 0.1, "end": 0.2, "score": 0.9}, {"word": "5"}],
            }
        ]
        joined = join_sentences("a 5", sentences, start_s=0.0, end_s=1.0)
        self.assertEqual([w["word"] for w in joined["words"]], ["a", "5"])
        self.assertEqual((joined["start"], joined["end"]), (0.1, 0.2))


if __name__ == "__main__":
    unittest.main()
