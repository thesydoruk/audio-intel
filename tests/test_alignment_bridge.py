"""Unit tests for HTTP ↔ WhisperX alignment bridge."""

from __future__ import annotations

import sys
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.align.ctc import CTCAligner
from audio_intel.audio.chunking import Chunk
from audio_intel.config import AlignmentConfig, load_config
from audio_intel.transcribe.alignment import (  # noqa: E402
    assign_segment_indices_to_chunks,
    group_speech_indices_by_language,
    merge_aligned_speech_segments,
    resolve_alignment_language,
    shift_speech_segments,
    speech_segments_to_transcript,
)
from audio_intel.transcribe.service import Transcriber
from audio_intel.types import SpeechSegment, TranscriptResult, Word


class ResolveAlignmentLanguageTest(unittest.TestCase):
    def test_prefers_configured_language(self):
        cfg = load_config()
        object.__setattr__(cfg, "alignment_language", "uk")
        self.assertEqual(resolve_alignment_language(cfg, ["en"], None), "uk")

    def test_falls_back_to_detected_language(self):
        cfg = load_config()
        object.__setattr__(cfg, "alignment_language", None)
        self.assertEqual(resolve_alignment_language(cfg, ["uk", "en"], None), "uk")


class GroupSpeechIndicesByLanguageTest(unittest.TestCase):
    def test_groups_by_segment_language_and_fallback(self):
        speech = [
            {"kind": "speech", "language": "uk", "start": 0.0, "end": 1.0, "text": "а"},
            {"kind": "speech", "language": "en", "start": 1.0, "end": 2.0, "text": "b"},
            {"kind": "speech", "start": 2.0, "end": 3.0, "text": "в"},
            {"kind": "speech", "language": "unknown", "start": 3.0, "end": 4.0, "text": "г"},
        ]
        groups = group_speech_indices_by_language(speech, "uk")
        self.assertEqual(groups["uk"], [0, 2, 3])
        self.assertEqual(groups["en"], [1])


class ShiftSpeechSegmentsTest(unittest.TestCase):
    def test_shifts_segment_and_word_times(self):
        speech = [
            {
                "kind": "speech",
                "start": 10.0,
                "end": 12.0,
                "text": "hi",
                "words": [{"word": "hi", "start": 10.2, "end": 11.8}],
            }
        ]
        local = shift_speech_segments(speech, -10.0)
        self.assertAlmostEqual(local[0]["start"], 0.0)
        self.assertAlmostEqual(local[0]["end"], 2.0)
        self.assertAlmostEqual(local[0]["words"][0]["start"], 0.2)
        restored = shift_speech_segments(local, 10.0)
        self.assertAlmostEqual(restored[0]["start"], 10.0)
        self.assertAlmostEqual(restored[0]["words"][0]["end"], 11.8)


class AssignSegmentsToChunksTest(unittest.TestCase):
    def test_assigns_by_midpoint(self):
        speech = [
            {"kind": "speech", "start": 0.5, "end": 1.5, "text": "a"},
            {"kind": "speech", "start": 30.2, "end": 31.0, "text": "b"},
        ]
        chunks = [Chunk(0.0, 28.0), Chunk(28.0, 56.0)]
        assigned = assign_segment_indices_to_chunks(speech, chunks, [0, 1])
        by_start = {chunk.start: indices for chunk, indices in assigned}
        self.assertEqual(by_start[0.0], [0])
        self.assertEqual(by_start[28.0], [1])


class AlignmentBridgeTest(unittest.TestCase):
    def test_round_trip_preserves_alignment_failed_flag(self):
        speech = [
            {
                "kind": "speech",
                "start": 0.0,
                "end": 1.0,
                "text": "привіт",
                "confidence": 0.9,
                "words": [{"word": "привіт", "start": 0.0, "end": 1.0}],
            }
        ]
        transcript = speech_segments_to_transcript(
            cfg=load_config(),
            path="clip.wav",
            speech_segments=speech,
            languages=["uk"],
            duration_sec=1.0,
            language_override=None,
        )
        aligned = TranscriptResult(
            video_id="request",
            source_audio="clip.wav",
            language="uk",
            duration_sec=1.0,
            segments=[
                SpeechSegment(
                    id=0,
                    start=0.1,
                    end=0.9,
                    text="привіт",
                    avg_logprob=-0.2,
                    no_speech_prob=0.1,
                    compression_ratio=1.0,
                    words=[
                        Word(word="при", start=0.1, end=0.4, probability=0.8),
                        Word(word="віт", start=0.4, end=0.9, probability=0.7),
                    ],
                    alignment_failed=False,
                )
            ],
            transcribed_at=transcript.transcribed_at,
            aligned_at="2026-01-01T00:00:00+00:00",
        )

        merged, failed_count = merge_aligned_speech_segments(speech, aligned)
        self.assertEqual(failed_count, 0)
        self.assertEqual(len(merged[0]["words"]), 2)
        self.assertAlmostEqual(merged[0]["start"], 0.1, places=3)
        self.assertFalse(merged[0]["alignment_failed"])

    def test_marks_segment_when_alignment_failed(self):
        speech = [
            {
                "kind": "speech",
                "start": 0.0,
                "end": 1.0,
                "text": "test",
                "confidence": 0.5,
            }
        ]
        aligned = TranscriptResult(
            video_id="request",
            source_audio="clip.wav",
            language="en",
            duration_sec=1.0,
            segments=[
                SpeechSegment(
                    id=0,
                    start=0.0,
                    end=1.0,
                    text="test",
                    avg_logprob=-0.5,
                    no_speech_prob=0.0,
                    compression_ratio=1.0,
                    words=[],
                    alignment_failed=True,
                )
            ],
            transcribed_at="2026-01-01T00:00:00+00:00",
            aligned_at="2026-01-01T00:00:00+00:00",
        )

        merged, failed_count = merge_aligned_speech_segments(speech, aligned)
        self.assertEqual(failed_count, 1)
        self.assertTrue(merged[0]["alignment_failed"])


class SentencesStayInTheirSegmentTest(unittest.TestCase):
    """A segment with several sentences comes back as one segment with all its words."""

    DICTIONARY = {"<pad>": 0, "|": 1, "a": 2, "b": 3, "h": 4, "i": 5}

    class _Splitter:
        @staticmethod
        def span_tokenize(text: str) -> list[tuple[int, int]]:
            spans, start = [], 0
            for index, char in enumerate(text):
                if char == ".":
                    spans.append((start, index + 1))
                    start = index + 2
            return spans

    @staticmethod
    def _emission(symbols: list[int]) -> np.ndarray:
        probs = np.full((len(symbols), 6), 0.02, dtype=np.float32)
        for frame, symbol in enumerate(symbols):
            probs[frame, symbol] = 0.9
        return np.log(probs)

    def test_two_sentences_then_another_segment(self) -> None:
        aligner = CTCAligner(AlignmentConfig(), language="en", device="cpu")
        wx_segments = [
            {"start": 0.0, "end": 0.2, "text": "Hi. Ab."},
            {"start": 0.2, "end": 0.3, "text": "Ba."},
        ]
        emissions = {
            # frames:        h  i  -  |  a  -  b  -  -  -
            0: self._emission([4, 5, 0, 1, 2, 0, 3, 0, 0, 0]),
            # frames:        b  -  a  -  -
            1: self._emission([3, 0, 2, 0, 0]),
        }
        metadata = {"dictionary": self.DICTIONARY, "language": "en", "type": "torchaudio"}
        with (
            mock.patch.object(aligner, "_emissions", return_value=emissions),
            mock.patch.object(aligner, "_sentence_splitter", return_value=self._Splitter()),
        ):
            aligned = aligner._align(wx_segments, object(), metadata, None, nullcontext)

        self.assertEqual([seg["text"] for seg in aligned], ["Hi. Ab.", "Ba."])
        self.assertEqual([w["word"] for w in aligned[0]["words"]], ["Hi.", "Ab."])
        self.assertEqual([w["word"] for w in aligned[1]["words"]], ["Ba."])

        original = [
            SpeechSegment(
                id=index,
                start=seg["start"],
                end=seg["end"],
                text=seg["text"],
                avg_logprob=-0.2,
                no_speech_prob=0.0,
                compression_ratio=1.0,
            )
            for index, seg in enumerate(wx_segments)
        ]
        mapped = aligner._map_aligned_segments(original, aligned)
        self.assertEqual([seg.text for seg in mapped], ["Hi. Ab.", "Ba."])
        # The first segment ends with its last sentence, not its first.
        self.assertEqual(mapped[0].end, mapped[0].words[-1].end)
        self.assertGreater(mapped[0].end, 0.1)
        self.assertGreaterEqual(mapped[1].start, 0.2)


class SegmentPastTheAudioTest(unittest.TestCase):
    """A segment Whisper ends after the audio keeps its word times inside the audio."""

    DICTIONARY = {"<pad>": 0, "|": 1, "a": 2, "b": 3}

    def test_word_times_are_not_stretched_over_the_missing_audio(self) -> None:
        aligner = CTCAligner(AlignmentConfig(), language="en", device="cpu")
        # 0.2 s of audio, ten 20 ms frames; Whisper says the segment runs to 0.4 s.
        audio = np.zeros(3200, dtype=np.float32)
        probs = np.full((10, 4), 0.02, dtype=np.float32)
        # frames:                    a  -  -  -  |  -  b  -  -  -
        for frame, symbol in enumerate([2, 0, 0, 0, 1, 0, 3, 0, 0, 0]):
            probs[frame, symbol] = 0.9
        metadata = {"dictionary": self.DICTIONARY, "language": "en", "type": "torchaudio"}
        splitter = mock.Mock()
        splitter.span_tokenize.return_value = [(0, 3)]
        with (
            mock.patch.object(aligner, "_emissions", return_value={0: np.log(probs)}),
            mock.patch.object(aligner, "_sentence_splitter", return_value=splitter),
        ):
            (aligned,) = aligner._align(
                [{"start": 0.0, "end": 0.4, "text": "a b"}], object(), metadata, audio, nullcontext
            )

        words = aligned["words"]
        self.assertEqual([w["word"] for w in words], ["a", "b"])
        self.assertEqual(words[1]["start"], 0.12)  # frame 6 of 20 ms frames, not of 40 ms ones
        self.assertLessEqual(aligned["end"], 0.2)


class MapAlignedSegmentsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = CTCAligner(AlignmentConfig(), language="en", device="cpu")
        self.original = [
            SpeechSegment(
                id=0,
                start=0.0,
                end=1.0,
                text="hello",
                avg_logprob=-0.2,
                no_speech_prob=0.0,
                compression_ratio=1.0,
            )
        ]

    def test_empty_words_marks_failed(self) -> None:
        mapped = self.aligner._map_aligned_segments(
            self.original,
            [{"start": 0.0, "end": 1.0, "text": "hello", "words": []}],
        )
        self.assertTrue(mapped[0].alignment_failed)

    def test_words_without_timestamps_mark_failed(self) -> None:
        mapped = self.aligner._map_aligned_segments(
            self.original,
            [{"start": 0.0, "end": 1.0, "text": "hello", "words": [{"word": "hello"}]}],
        )
        self.assertTrue(mapped[0].alignment_failed)

    def test_words_with_timestamps_succeed(self) -> None:
        mapped = self.aligner._map_aligned_segments(
            self.original,
            [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "hello",
                    "words": [{"word": "hello", "start": 0.1, "end": 0.9, "score": 0.8}],
                }
            ],
        )
        self.assertFalse(mapped[0].alignment_failed)
        self.assertEqual(len(mapped[0].words), 1)


class ApplyAlignmentPerLanguageTest(unittest.TestCase):
    def test_aligns_each_language_group_separately(self) -> None:
        cfg = replace(load_config(), alignment_enabled=True, alignment_language=None)

        with (
            mock.patch("audio_intel.transcribe.service.WhisperEngine"),
            mock.patch("audio_intel.transcribe.service.VadPipeline"),
            mock.patch("audio_intel.transcribe.service.AudioEventDetector"),
            mock.patch("audio_intel.transcribe.service.SpeakerDiarizer"),
            mock.patch("audio_intel.transcribe.service.SpeakerEmbedder"),
            mock.patch("audio_intel.align.CTCAligner"),
        ):
            transcriber = Transcriber(cfg)

        speech = [
            {"kind": "speech", "start": 0.0, "end": 1.0, "text": "привіт", "language": "uk"},
            {"kind": "speech", "start": 1.0, "end": 2.0, "text": "hello", "language": "en"},
        ]
        calls: list[tuple[str, list[str]]] = []

        def fake_align(language: str, subset: list[dict], **_kwargs):
            calls.append((language, [seg["text"] for seg in subset]))
            merged = [{**seg, "alignment_failed": False} for seg in subset]
            return merged, 0, "2026-01-01T00:00:00+00:00"

        media = mock.MagicMock()
        media.whisper_path = "whisper.wav"
        with mock.patch.object(transcriber, "_align_segment_subset", side_effect=fake_align):
            updated, meta = transcriber._apply_alignment(
                media,
                speech,
                ["uk", "en"],
                2.0,
                None,
            )

        self.assertTrue(meta["alignment_applied"])
        self.assertEqual({lang for lang, _ in calls}, {"uk", "en"})
        self.assertEqual(updated[0]["text"], "привіт")
        self.assertEqual(updated[1]["text"], "hello")

    def test_word_edges_follow_the_sound_of_the_chunk(self) -> None:
        """The CTC model's edges sit inside the word; the response has where it sounds."""
        import numpy as np
        from audio_intel.audio.chunking import Chunk

        cfg = replace(load_config(), alignment_enabled=True, alignment_language="en")
        with (
            mock.patch("audio_intel.transcribe.service.WhisperEngine"),
            mock.patch("audio_intel.transcribe.service.VadPipeline"),
            mock.patch("audio_intel.transcribe.service.AudioEventDetector"),
            mock.patch("audio_intel.transcribe.service.SpeakerDiarizer"),
            mock.patch("audio_intel.transcribe.service.SpeakerEmbedder"),
            mock.patch("audio_intel.align.CTCAligner"),
        ):
            transcriber = Transcriber(cfg)

        # The chunk starts 10 s into the file: 0.5 s of silence, 1 s of voice, 0.5 s of silence.
        rate = 16000
        tone = 0.5 * np.sin(2 * np.pi * 200 * np.arange(rate) / rate)
        audio = np.concatenate([np.zeros(rate // 2), tone, np.zeros(rate // 2)]).astype(np.float32)
        media = mock.MagicMock()
        media.whisper_path = "whisper.wav"
        media.read_whisper_window.return_value = audio
        speech = [{"kind": "speech", "start": 10.4, "end": 11.6, "text": "hello there"}]

        def fake_align(language: str, subset: list[dict], **_kwargs):
            words = [
                {"word": "hello", "start": 10.6, "end": 10.9, "probability": 0.9},
                {"word": "there", "start": 11.0, "end": 11.4, "probability": 0.9},
            ]
            merged = [{**subset[0], "start": 10.6, "end": 11.4, "words": words}]
            return merged, 0, "2026-01-01T00:00:00+00:00"

        with mock.patch.object(transcriber, "_align_segment_subset", side_effect=fake_align):
            updated, _meta = transcriber._apply_alignment(
                media, speech, ["en"], 12.0, None, chunks=[Chunk(10.0, 12.0)]
            )

        hello, there = updated[0]["words"]
        self.assertAlmostEqual(hello["start"], 10.5, places=2)
        self.assertEqual(hello["end"], 11.0)
        self.assertEqual(there["start"], 11.0)
        self.assertAlmostEqual(there["end"], 11.5, places=2)
        self.assertEqual((updated[0]["start"], updated[0]["end"]), (hello["start"], there["end"]))


class AlignedConfidenceTest(unittest.TestCase):
    """Alignment moves timestamps only; confidence must survive into the response."""

    def test_confidence_and_speaker_carry_over_and_summary_does_not_crash(self) -> None:
        from audio_intel.transcribe.segments import apply_aligned_segments, overall_confidence
        from audio_intel.types import SpeechSegment

        aligner = CTCAligner(AlignmentConfig(), language="en", device="cpu")
        original = SpeechSegment(
            id=0,
            start=0.0,
            end=1.0,
            text="hi",
            avg_logprob=-0.1,
            no_speech_prob=0.0,
            compression_ratio=1.0,
            confidence=0.9,
            speaker_id="spk_0",
        )
        mapped = aligner._map_aligned_segments(
            [original],
            [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "hi",
                    "words": [{"word": "hi", "start": 0.1, "end": 0.5, "score": 0.8}],
                }
            ],
        )
        self.assertEqual(mapped[0].confidence, 0.9)
        self.assertEqual(mapped[0].speaker_id, "spk_0")

        speech = [{"kind": "speech", "start": 0.0, "end": 1.0, "text": "hi", "confidence": 0.9}]
        merged, _ = apply_aligned_segments(speech, mapped)
        self.assertEqual(merged[0]["confidence"], 0.9)
        self.assertEqual(overall_confidence(merged), 0.9)

    def test_summary_derives_missing_confidence_from_logprob(self) -> None:
        from audio_intel.transcribe.segments import overall_confidence

        segments = [
            {
                "kind": "speech",
                "start": 0.0,
                "end": 1.0,
                "text": "a",
                "confidence": None,
                "avg_logprob": 0.0,
            },
            {"kind": "speech", "start": 1.0, "end": 2.0, "text": "b", "confidence": None},
        ]
        self.assertEqual(overall_confidence(segments), 0.5)


if __name__ == "__main__":
    unittest.main()
