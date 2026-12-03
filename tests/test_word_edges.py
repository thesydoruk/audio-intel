"""Word edges next to a pause follow the sound (``audio_intel.align.edges``)."""

from __future__ import annotations

import unittest

import numpy as np
from audio_intel.align.edges import LevelWindow, settle_word_edges

RATE = 16000


def _audio(*pieces: tuple[float, float]) -> np.ndarray:
    """A waveform of ``(seconds, amplitude)`` stretches of a 200 Hz tone."""
    out = []
    for seconds, amplitude in pieces:
        t = np.arange(int(round(seconds * RATE))) / RATE
        out.append((amplitude * np.sin(2 * np.pi * 200 * t)).astype(np.float32))
    return np.concatenate(out)


def _segment(*words: tuple[str, float, float]) -> dict:
    return {
        "kind": "speech",
        "start": words[0][1],
        "end": words[-1][2],
        "text": " ".join(word for word, _, _ in words),
        "words": [
            {"word": word, "start": start, "end": end, "probability": 0.9}
            for word, start, end in words
        ],
    }


class WordEdgesTest(unittest.TestCase):
    def test_edges_move_out_to_where_the_sound_starts_and_stops(self) -> None:
        # silence 0.5 s, voice 1.0 s, silence 0.5 s; the aligner put the word inside it
        audio = _audio((0.5, 0.0), (1.0, 0.5), (0.5, 0.0))
        window = LevelWindow.of(audio)
        (segment,) = settle_word_edges([_segment(("hello", 0.62, 1.38))], [window])
        word = segment["words"][0]
        self.assertAlmostEqual(word["start"], 0.5, places=2)
        self.assertAlmostEqual(word["end"], 1.5, places=2)
        self.assertEqual((segment["start"], segment["end"]), (word["start"], word["end"]))

    def test_an_edge_does_not_pass_the_neighbouring_word(self) -> None:
        audio = _audio((0.2, 0.0), (1.6, 0.5), (0.2, 0.0))
        window = LevelWindow.of(audio)
        (segment,) = settle_word_edges([_segment(("one", 0.3, 0.9), ("two", 1.0, 1.7))], [window])
        one, two = segment["words"]
        self.assertEqual(one["end"], 1.0)  # the sound goes on: up to the next word
        self.assertEqual(two["start"], 1.0)
        self.assertAlmostEqual(one["start"], 0.2, places=2)
        self.assertAlmostEqual(two["end"], 1.8, places=2)

    def test_a_pause_between_two_words_stays_a_pause(self) -> None:
        audio = _audio((0.2, 0.0), (0.6, 0.5), (0.6, 0.0), (0.6, 0.5), (0.2, 0.0))
        window = LevelWindow.of(audio)
        (segment,) = settle_word_edges([_segment(("one", 0.3, 0.7), ("two", 1.5, 1.9))], [window])
        one, two = segment["words"]
        self.assertAlmostEqual(one["end"], 0.8, places=2)
        self.assertAlmostEqual(two["start"], 1.4, places=2)

    def test_sound_that_goes_on_past_the_reach_leaves_the_edge(self) -> None:
        # Voice for a second on both sides of the word and no other word there: speech the
        # recogniser left out. Its sound must not come into this word.
        audio = _audio((2.0, 0.5), (1.0, 0.0))
        window = LevelWindow.of(audio)
        (segment,) = settle_word_edges([_segment(("long", 0.9, 1.1))], [window])
        word = segment["words"][0]
        self.assertEqual((word["start"], word["end"]), (0.9, 1.1))
        # a long last sound that does stop within reach is followed to its end
        (segment,) = settle_word_edges([_segment(("long", 1.2, 1.6))], [window])
        self.assertAlmostEqual(segment["words"][0]["end"], 2.0, places=2)
        self.assertEqual(segment["words"][0]["start"], 1.2)

    def test_an_edge_never_moves_inwards(self) -> None:
        # a word the aligner put over silence keeps its times
        silent = LevelWindow.of(_audio((0.5, 0.5), (1.5, 0.0)))
        (segment,) = settle_word_edges([_segment(("lost", 1.0, 1.4))], [silent])
        self.assertEqual((segment["words"][0]["start"], segment["words"][0]["end"]), (1.0, 1.4))

    def test_a_quiet_word_does_not_run_along_the_breath_after_it(self) -> None:
        # A loud word, a pause, a word 40 dB quieter, then 0.3 s of breath 20 dB under it.
        audio = _audio((0.2, 0.0), (0.5, 0.5), (0.5, 0.0), (0.3, 0.005), (0.3, 0.0005), (0.5, 0.0))
        window = LevelWindow.of(audio)
        (segment,) = settle_word_edges(
            [_segment(("loud", 0.25, 0.65), ("quiet", 1.25, 1.45))], [window]
        )
        quiet = segment["words"][1]
        self.assertAlmostEqual(quiet["start"], 1.2, places=2)
        self.assertAlmostEqual(quiet["end"], 1.5, places=2)  # its own sound, not the breath

    def test_steady_noise_as_loud_as_the_fading_voice_leaves_the_edges(self) -> None:
        rng = np.random.default_rng(1)
        audio = _audio((0.5, 0.0), (1.0, 0.5), (0.5, 0.0))
        fade = np.linspace(1.0, 0.0, int(0.2 * RATE), dtype=np.float32)
        audio[int(1.3 * RATE) : int(1.5 * RATE)] *= fade
        quiet = audio + rng.normal(0, 0.0005, len(audio)).astype(np.float32)
        noisy = audio + rng.normal(0, 0.1, len(audio)).astype(np.float32)
        words = [_segment(("hello", 0.6, 1.3))]
        (clean,) = settle_word_edges(words, [LevelWindow.of(quiet)])
        (drowned,) = settle_word_edges(words, [LevelWindow.of(noisy)])
        self.assertGreater(clean["words"][0]["end"], 1.4)
        self.assertLess(drowned["words"][0]["end"], clean["words"][0]["end"])
        self.assertGreaterEqual(drowned["words"][0]["end"], 1.3)

    def test_windows_carry_their_offset_and_segments_bound_each_other(self) -> None:
        # Two chunks of one file: [10, 12] and [12, 14], voice all the way through both.
        first = LevelWindow.of(_audio((0.5, 0.0), (1.5, 0.5)), offset_s=10.0)
        second = LevelWindow.of(_audio((1.5, 0.5), (0.5, 0.0)), offset_s=12.0)
        a, b = settle_word_edges(
            [_segment(("end", 11.5, 11.9)), _segment(("start", 12.1, 12.4))], [first, second]
        )
        self.assertEqual(a["end"], 12.0)  # the end of the audio it was aligned on
        self.assertEqual(b["start"], 12.0)  # not before the previous segment's last word
        self.assertEqual(a["start"], 11.5)  # voice for a second before it: stays
        self.assertEqual((a["end"], b["start"]), (a["words"][-1]["end"], b["words"][0]["start"]))

    def test_a_window_without_a_quiet_stretch_moves_nothing(self) -> None:
        # No frame to take as the floor: the rule cannot tell sound from background.
        window = LevelWindow.of(_audio((2.0, 0.5)))
        segment = _segment(("word", 0.9, 1.1))
        self.assertEqual(settle_word_edges([segment], [window])[0]["words"], segment["words"])

    def test_segments_without_words_or_levels_are_left_as_they_are(self) -> None:
        audio = _audio((3.0, 0.5), (1.0, 0.0))
        failed = {"kind": "speech", "start": 1.0, "end": 1.5, "text": "x", "words": []}
        aligned = _segment(("word", 1.6, 2.0))
        untouched = _segment(("other", 2.4, 2.6))
        out = settle_word_edges([failed, aligned, untouched], [None, LevelWindow.of(audio), None])
        self.assertIs(out[0], failed)
        self.assertEqual(out[1]["words"][0]["start"], 1.5)  # the wordless segment bounds it
        self.assertEqual(out[1]["words"][0]["end"], 2.4)  # and so does a word that stays put
        self.assertEqual(out[2]["words"][0], untouched["words"][0])
        self.assertEqual(aligned["words"][0]["start"], 1.6)  # the input is not changed

    def test_no_audio_gives_an_empty_window(self) -> None:
        window = LevelWindow.of(np.zeros(10, dtype=np.float32))
        self.assertEqual(len(window.levels), 0)
        segment = _segment(("word", 0.0, 0.1))
        self.assertEqual(settle_word_edges([segment], [window])[0]["words"], segment["words"])


if __name__ == "__main__":
    unittest.main()
