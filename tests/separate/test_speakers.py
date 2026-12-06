from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from audio_intel.separate.config import load_config
from audio_intel.separate.models.base import Diarizer
from audio_intel.separate.models.embeddings.stub import StubEmbedder
from audio_intel.separate.models.tse.blind import BlindSeparationTSE, pick_source, source_gains
from audio_intel.separate.pipeline.orchestrator import SpeakerExtractPipeline
from audio_intel.separate.pipeline.speakers import (
    clean_labels,
    label_activity,
    one_voice_overlaps,
    other_speaker,
    rename_labels,
    solo_frames,
    solo_vectors,
    split_pieces,
)
from audio_intel.separate.types import DiarizationResult, DiarizationSegment, TimeSpan

SR = 16000


def _tone(freq: float, seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _seg(label: str, start: float, end: float) -> DiarizationSegment:
    return DiarizationSegment(label, TimeSpan(start, end))


def _embed():
    embedder = StubEmbedder(device="cpu", dtype="float32")
    embedder.load()
    return lambda clip: embedder.embed(clip, SR)


# ------------------------------------------------------------------ solo frames
def test_solo_frames_keep_a_margin_from_the_other_speaker():
    activity = label_activity([_seg("a", 0.0, 2.0), _seg("b", 1.5, 3.0)], n_frames=300)
    solo_a = solo_frames(activity, "a", margin_s=0.25)
    # b starts at 1.5 s: a is alone up to 1.25 s, not up to 1.5 s
    assert solo_a[:125].all() and not solo_a[125:].any()
    solo_b = solo_frames(activity, "b", margin_s=0.25)
    assert not solo_b[:225].any() and solo_b[225:300].all()
    assert solo_frames(activity, "a", margin_s=0.0)[:150].all()


def test_split_pieces_keeps_a_long_rest_and_drops_a_sliver():
    pieces = split_pieces(np.zeros(int(7.5 * SR), np.float32), SR)
    assert [len(p) / SR for p in pieces] == [3.0, 3.0, 1.5]
    assert [len(p) / SR for p in split_pieces(np.zeros(int(6.4 * SR), np.float32), SR)] == [
        3.0,
        3.0,
    ]
    assert len(split_pieces(np.zeros(int(0.7 * SR), np.float32), SR)) == 1
    assert split_pieces(np.zeros(int(0.3 * SR), np.float32), SR) == []


def test_solo_vectors_use_only_the_audio_where_a_speaker_is_alone():
    # a: 110 Hz for 4 s; b: 1800 Hz from 3 s to 7 s; they overlap for a second
    audio = np.zeros(8 * SR, np.float32)
    audio[: 4 * SR] += _tone(110, 4)
    audio[3 * SR : 7 * SR] += _tone(1800, 4)
    segments = [_seg("a", 0.0, 4.0), _seg("b", 3.0, 7.0)]
    vectors, solo_s, total_s = solo_vectors(audio, SR, segments, _embed())
    assert abs(solo_s["a"] - 2.75) < 0.02 and abs(solo_s["b"] - 2.75) < 0.02
    assert abs(total_s["a"] - 4.0) < 0.02
    embed = _embed()
    pure_a, pure_b = embed(_tone(110, 2.75)), embed(_tone(1800, 2.75))
    assert float(vectors["a"][0] @ pure_a) > 0.99
    assert float(vectors["b"][0] @ pure_b) > 0.99
    assert float(vectors["a"][0] @ pure_b) < 0.5


def test_a_speaker_who_is_never_alone_has_no_solo_vectors():
    audio = _tone(110, 4) + _tone(1800, 4)
    vectors, solo_s, _ = solo_vectors(
        audio, SR, [_seg("a", 0.0, 4.0), _seg("b", 0.0, 4.0)], _embed()
    )
    assert vectors == {} and solo_s == {"a": 0.0, "b": 0.0}


# ---------------------------------------------------------------- label cleanup
def _three_label_scene() -> tuple[np.ndarray, list[DiarizationSegment]]:
    audio = np.zeros(14 * SR, np.float32)
    audio[: 4 * SR] = _tone(110, 4)  # a
    audio[5 * SR : 9 * SR] = _tone(1800, 4)  # b
    audio[10 * SR : 11 * SR] = _tone(110, 1)  # c: one second of a's voice
    audio[11 * SR + SR // 2 : 14 * SR] = _tone(1800, 2.5)  # d: b's voice again, long enough to stay
    segments = [_seg("a", 0, 4), _seg("b", 5, 9), _seg("c", 10, 11), _seg("d", 11.5, 14)]
    return audio, segments


def test_clean_labels_merges_a_short_label_and_a_split_voice():
    audio, segments = _three_label_scene()
    cleaned, merges = clean_labels(audio, SR, segments, _embed())
    assert {s.local_speaker for s in cleaned} == {"a", "b"}
    by_from = {m["from"]: m for m in merges}
    assert by_from["c"]["into"] == "a" and by_from["c"]["reason"] == "short"
    assert by_from["d"]["into"] == "b" and by_from["d"]["reason"] >= 0.6
    spans = sorted((s.local_speaker, s.span.start, s.span.end) for s in cleaned)
    assert spans == [("a", 0, 4), ("a", 10, 11), ("b", 5, 9), ("b", 11.5, 14)]


def test_clean_labels_leaves_two_different_voices_alone():
    audio, segments = _three_label_scene()
    cleaned, merges = clean_labels(audio, SR, segments[:2], _embed())
    assert cleaned == segments[:2] and merges == []


def test_clean_labels_thresholds_can_switch_each_step_off():
    audio, segments = _three_label_scene()
    cleaned, _ = clean_labels(audio, SR, segments, _embed(), min_label_s=0.0, merge_similarity=1.1)
    assert {s.local_speaker for s in cleaned} == {"a", "b", "c", "d"}


# --------------------------------------------------- one voice in a short take
def _one_source(clip: np.ndarray) -> np.ndarray:
    """A separator that hears one voice: all of it in the first source."""
    return np.stack([clip, np.zeros_like(clip)])


def _two_sources(clip: np.ndarray) -> np.ndarray:
    """A separator that hears two voices: the take split evenly between two sources."""
    return np.stack([0.5 * clip, 0.5 * clip + 0.01])


SHORT_TAKE = [_seg("a", 0.1, 1.2), _seg("b", 0.6, 1.6)]  # a bark split in two, 0.6 s shared


def test_one_voice_overlaps_joins_a_split_voice_in_a_short_take():
    audio = _tone(150, 2.0)
    cleaned, merges = one_voice_overlaps(audio, SR, SHORT_TAKE, _one_source)
    assert [(s.local_speaker, s.span.start, s.span.end) for s in cleaned] == [("a", 0.1, 1.6)]
    assert merges[0]["from"] == "b" and merges[0]["into"] == "a"
    assert merges[0]["reason"] == "one_voice" and merges[0]["weak_share"] < 0.02


def test_one_voice_overlaps_keeps_two_voices_talking_at_once():
    audio = _tone(150, 2.0)
    cleaned, merges = one_voice_overlaps(audio, SR, SHORT_TAKE, _two_sources)
    assert cleaned == SHORT_TAKE and merges == []


def test_one_voice_overlaps_leaves_hand_overs_long_labels_and_three_voices_alone():
    audio = _tone(150, 4.0)
    hand_over = [_seg("a", 0.1, 1.0), _seg("b", 1.0, 1.9)]
    assert one_voice_overlaps(audio, SR, hand_over, _one_source) == (hand_over, [])
    # a label of min_label_s or more: the cleanup's own rules decide, not this one
    long_a = [_seg("a", 0.0, 2.5), _seg("b", 2.0, 3.0)]
    assert one_voice_overlaps(audio, SR, long_a, _one_source) == (long_a, [])
    # a sliver of shared frames is not enough to judge
    sliver = [_seg("a", 0.1, 1.0), _seg("b", 0.9, 1.9)]
    assert one_voice_overlaps(audio, SR, sliver, _one_source) == (sliver, [])
    # three labels: two separator sources do not stand for three voices
    three = [*SHORT_TAKE, _seg("c", 1.7, 2.5)]
    assert one_voice_overlaps(audio, SR, three, _one_source) == (three, [])


def test_rename_labels_joins_turns_that_touch():
    out = rename_labels([_seg("a", 0, 1), _seg("b", 1, 2), _seg("a", 5, 6)], {"b": "a"})
    assert [(s.local_speaker, s.span.start, s.span.end) for s in out] == [("a", 0, 2), ("a", 5, 6)]


def test_other_speaker_is_the_one_talking_most_in_the_span():
    segments = [_seg("a", 0, 10), _seg("b", 2, 3), _seg("c", 2.5, 6)]
    assert other_speaker(segments, "a", TimeSpan(2, 4)) == "c"
    assert other_speaker(segments, "a", TimeSpan(7, 8)) is None


# --------------------------------------------------------------- source choice
def test_pick_source_alone_takes_the_nearest():
    assert pick_source([0.2, 0.6])[0] == 1
    assert pick_source([None, 0.1])[0] == 1
    assert pick_source([None, None])[0] == 0


def test_pick_source_jointly_does_not_give_one_source_to_both_speakers():
    # Both profiles lean towards source 0 (the louder voice). Alone, both speakers take it.
    own_a, own_b = [0.50, 0.30], [0.45, 0.05]
    assert pick_source(own_a)[0] == 0 and pick_source(own_b)[0] == 0
    # Together: a + b' = 0.50 + 0.05 against 0.30 + 0.45, so a takes source 1 and b source 0.
    assert pick_source(own_a, own_b)[0] == 1
    assert pick_source(own_b, own_a)[0] == 0


def test_pick_source_by_elimination_when_only_the_other_voice_is_known():
    assert pick_source([None, None], [0.7, 0.1])[0] == 1


class _TwoToneSeparator(BlindSeparationTSE):
    """A separator that knows the answer: source 0 is the low tone, source 1 the high one."""

    name = "two_tone"

    def _load_model(self) -> object:
        return object()

    def _separate_sources(self, piece: np.ndarray) -> np.ndarray:
        n = len(piece)
        return np.stack([_tone(110, n / SR)[:n], _tone(1800, n / SR, amp=0.1)[:n]])


def test_blind_separation_returns_each_speakers_own_source():
    embedder = StubEmbedder(device="cpu", dtype="float32")
    embedder.load()
    tse = _TwoToneSeparator({}, embedder=embedder, device="cpu")
    low, high = embedder.embed(_tone(110, 2), SR), embedder.embed(_tone(1800, 2), SR)
    mix = _tone(110, 2) + _tone(1800, 2, amp=0.1)

    def dominant(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x))
        return float(np.argmax(spec) * SR / len(x))

    out_low = tse.extract(mix, SR, target_embedding=low, competing_embedding=high)
    out_high = tse.extract(mix, SR, target_embedding=high, competing_embedding=low)
    assert abs(dominant(out_low) - 110) < 5 and abs(dominant(out_high) - 1800) < 5
    # The target unknown, the other voice known: the source that is not the other voice.
    assert abs(dominant(tse.extract(mix, SR, competing_embedding=low)) - 1800) < 5


class _LoudInvertedSeparator(_TwoToneSeparator):
    """The right sources at a level and polarity of the separator's own."""

    scales = (-40.0, -40.0)

    def _separate_sources(self, piece: np.ndarray) -> np.ndarray:
        return np.asarray(self.scales)[:, None] * super()._separate_sources(piece)


class _OwnScalePerSourceSeparator(_LoudInvertedSeparator):
    """Every source at a level and polarity of its own, as a scale-invariant model gives."""

    scales = (-40.0, 3.0)


@pytest.mark.parametrize("separator", [_LoudInvertedSeparator, _OwnScalePerSourceSeparator])
def test_separated_sources_come_back_at_the_level_they_have_in_the_mixture(separator):
    embedder = StubEmbedder(device="cpu", dtype="float32")
    embedder.load()
    tse = separator({}, embedder=embedder, device="cpu")
    low, high = _tone(110, 2), _tone(1800, 2, amp=0.1)

    out = tse.extract(
        low + high,
        SR,
        target_embedding=embedder.embed(high, SR),
        competing_embedding=embedder.embed(low, SR),
    )

    # Not 40 times louder, not peak-limited to full scale, not upside down: the quiet tone itself.
    np.testing.assert_allclose(out, high, atol=1e-3)


def test_source_gains_leave_silence_and_garbage_alone():
    mix = _tone(110, 0.5)
    silent = np.zeros_like(mix)
    np.testing.assert_array_equal(source_gains(mix, np.stack([silent, silent])), [1.0, 1.0])
    np.testing.assert_array_equal(
        source_gains(mix, np.full((2, len(mix)), np.nan, dtype=np.float32)), [1.0, 1.0]
    )
    # One usable source: it alone is fitted to the mixture.
    np.testing.assert_allclose(source_gains(mix, np.stack([silent, 4 * mix])), [1.0, 0.25])


def test_source_gains_share_the_mixture_between_sources_that_barely_differ():
    mix = _tone(110, 0.5)
    rng = np.random.default_rng(0)
    twin = mix + 1e-4 * rng.standard_normal(len(mix)).astype(np.float32)
    # Two copies, and two copies of opposite polarity: half the mixture each, not +g and -g
    # with a huge g that happens to cancel.
    np.testing.assert_allclose(source_gains(mix, np.stack([mix, twin])), [0.5, 0.5], atol=1e-3)
    np.testing.assert_allclose(source_gains(mix, np.stack([mix, -twin])), [0.5, -0.5], atol=1e-3)
    for sources in (np.stack([mix, twin]), np.stack([30 * mix, -twin])):
        scaled = sources * source_gains(mix, sources)[:, None]
        assert np.abs(scaled).max() <= np.abs(mix).max() * 1.01


# ------------------------------------------------------------------- pipeline
class _FixedDiarizer(Diarizer):
    """Turns given by the test, so the pipeline's own steps are what is checked."""

    name = "fixed"

    def __init__(self, turns: list[tuple[str, float, float]]) -> None:
        super().__init__(device="cpu", dtype="float32")
        self.turns = turns

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def process(self, audio, sample_rate, *, min_speakers=None, max_speakers=None, offset=0.0):
        return DiarizationResult(segments=[_seg(*turn) for turn in self.turns])


TURNS = [("x", 0.5, 3.0), ("y", 4.0, 7.0)]


def _pipeline(tmp_path: Path, turns=TURNS, **extra) -> SpeakerExtractPipeline:
    overrides = {
        "separation": {"backend": "residual"},
        "diarization": {"backend": "stub", "mode": "full", "cleanup": {"enabled": False}},
        "embeddings": {"backend": "stub", "min_segment_duration": 0.3},
        "overlap": {"backend": "stub"},
        "tse": {"backend": "adaptive_wiener"},
        "super_resolution": {"backend": "soxr_hq"},
        "device": {"device": "cpu", "dtype": "float32"},
        "cache": {"dir": str(tmp_path / "cache"), "enabled": False},
        "output": {"write_html_report": False},
    }
    for key, value in extra.items():
        overrides.setdefault(key, {}).update(value)
    pipeline = SpeakerExtractPipeline(load_config(overrides=overrides))
    pipeline._diarizer = _FixedDiarizer(turns)
    return pipeline


def _two_turn_file(path: Path, first: float, second: float) -> None:
    sr = 48000
    t = np.arange(8 * sr, dtype=np.float32) / sr
    audio = np.zeros_like(t)
    audio[sr // 2 : 3 * sr] = 0.2 * np.sin(2 * np.pi * first * t[: 3 * sr - sr // 2])
    audio[4 * sr : 7 * sr] = 0.2 * np.sin(2 * np.pi * second * t[: 3 * sr])
    sf.write(path, audio, sr)


def _extra(result) -> dict:
    return json.loads(Path(result.metadata_path).read_text(encoding="utf-8"))["extra"]


def test_profiles_do_not_carry_over_to_the_next_file(tmp_path: Path):
    """One pipeline object serves many files: the second must not inherit the first's voices."""
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    _two_turn_file(first, 110, 180)
    _two_turn_file(second, 900, 2500)
    shared = _pipeline(tmp_path)
    shared.run(first, tmp_path / "out1")
    after_first = _extra(shared.run(second, tmp_path / "out2"))["profiles"]
    alone = _extra(_pipeline(tmp_path).run(second, tmp_path / "out3"))["profiles"]
    assert after_first == alone
    assert set(alone) == {"speaker_00", "speaker_01"}
    assert all(p["source"] == "solo_frames" and p["samples"] == 1 for p in alone.values())


def test_profile_source_turns_is_still_available(tmp_path: Path):
    wav = tmp_path / "mix.wav"
    _two_turn_file(wav, 110, 180)
    result = _pipeline(tmp_path, embeddings={"profile_source": "turns"}).run(wav, tmp_path / "out")
    profiles = _extra(result)["profiles"]
    assert profiles and all(p["source"] == "turns" for p in profiles.values())


def test_a_speaker_who_is_never_alone_gets_a_profile_marked_as_not_clean(tmp_path: Path):
    wav = tmp_path / "mix.wav"
    _two_turn_file(wav, 110, 180)
    turns = [("x", 0.5, 7.0), ("y", 4.0, 7.0)]  # y talks only while x does
    profiles = _extra(_pipeline(tmp_path, turns=turns).run(wav, tmp_path / "out"))["profiles"]
    assert profiles["speaker_00"]["source"] == "solo_frames"
    assert profiles["speaker_01"]["source"] == "longest_turn"


def test_label_cleanup_runs_in_the_pipeline(tmp_path: Path):
    """Two labels, one voice in the file: one speaker track once the cleanup is on."""
    wav = tmp_path / "one_voice.wav"
    _two_turn_file(wav, 150, 150)
    off = _pipeline(tmp_path).run(wav, tmp_path / "off")
    on = _pipeline(tmp_path, diarization={"cleanup": {"enabled": True}}).run(wav, tmp_path / "on")
    assert len(off.speaker_files) == 2 and len(on.speaker_files) == 1
    assert len(_extra(on)["label_merges"]) == 1
    assert [(s.span.start, s.span.end) for s in on.segments] == [(0.5, 3.0), (4.0, 7.0)]


class _OneVoiceSeparator(BlindSeparationTSE):
    """A separator that hears one voice in whatever it is given, and remembers what that was."""

    name = "one_voice"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pieces: list[np.ndarray] = []

    def _load_model(self) -> object:
        return object()

    def _separate_sources(self, piece: np.ndarray) -> np.ndarray:
        self.pieces.append(piece)
        return np.stack([piece, np.zeros_like(piece)])


class _NoModelSeparator(_OneVoiceSeparator):
    def _load_model(self) -> object:
        raise RuntimeError("no weights")


def test_the_separator_can_be_asked_for_its_sources_alone():
    tse = _OneVoiceSeparator({}, device="cpu")
    sources = tse.separate(_tone(150, 0.5, amp=0.03))
    assert sources.shape == (2, SR // 2)
    # The separator gets the clip at a level it was trained on, however quiet the take is.
    assert abs(float(np.abs(tse.pieces[0]).max()) - 0.9) < 1e-3
    assert _NoModelSeparator({}, device="cpu").separate(_tone(150, 0.5)) is None


SPLIT_BARK = [("x", 0.1, 1.2), ("y", 0.6, 1.6)]


def _short_take(path: Path) -> None:
    sr = 48000
    t = np.arange(2 * sr, dtype=np.float32) / sr
    audio = np.zeros_like(t)
    audio[sr // 10 : int(1.6 * sr)] = 0.2 * np.sin(2 * np.pi * 150 * t[: int(1.6 * sr) - sr // 10])
    sf.write(path, audio, sr)


def test_a_short_take_the_diarizer_split_in_two_is_one_speaker(tmp_path: Path):
    """A bark too short for voice profiles: the separator says the two labels are one voice."""
    wav = tmp_path / "bark.wav"
    _short_take(wav)
    cleanup = {"diarization": {"cleanup": {"enabled": True}}}

    pipeline = _pipeline(tmp_path, turns=SPLIT_BARK, **cleanup)
    pipeline._tse = _OneVoiceSeparator({}, embedder=pipeline.embedder(), device="cpu")
    result = pipeline.run(wav, tmp_path / "on")
    assert len(result.speaker_files) == 1
    assert [(s.span.start, s.span.end) for s in result.segments] == [(0.1, 1.6)]
    (merge,) = _extra(result)["label_merges"]
    assert merge["reason"] == "one_voice" and merge["from"] == "y" and merge["into"] == "x"

    # Switched off, or with an extractor that does not separate, the labels stay as they came.
    switched_off = {"diarization": {"cleanup": {"enabled": True, "one_voice_share": 0}}}
    off = _pipeline(tmp_path, turns=SPLIT_BARK, **switched_off)
    off._tse = _OneVoiceSeparator({}, embedder=off.embedder(), device="cpu")
    assert len(off.run(wav, tmp_path / "off").speaker_files) == 2
    wiener = _pipeline(tmp_path, turns=SPLIT_BARK, **cleanup)
    assert len(wiener.run(wav, tmp_path / "wiener").speaker_files) == 2


def test_the_one_voice_check_does_not_load_the_separator_for_a_long_recording(tmp_path: Path):
    wav = tmp_path / "mix.wav"
    _two_turn_file(wav, 110, 1800)
    pipeline = _pipeline(tmp_path, diarization={"cleanup": {"enabled": True}})
    pipeline._tse = _OneVoiceSeparator({}, embedder=pipeline.embedder(), device="cpu")
    assert len(pipeline.run(wav, tmp_path / "out").speaker_files) == 2
    assert not pipeline._tse.loaded
