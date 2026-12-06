"""Unit tests for WAV window reads that avoid loading the full file into RAM."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.audio.decode import (  # noqa: E402
    decode_to_wav_in_process,
    extract_wav_window,
    load_audio_spans,
    load_audio_window,
)


def _write_pcm_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        pcm = np.clip(samples, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        handle.writeframes(pcm.tobytes())


class WavWindowReadTest(unittest.TestCase):
    def test_load_audio_window_reads_slice_and_is_writable(self) -> None:
        sample_rate = 16000
        samples = np.linspace(-0.5, 0.5, sample_rate * 2, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            _write_pcm_wav(wav_path, samples, sample_rate)
            window = load_audio_window(wav_path, sample_rate, 0.5, 0.25)
        finally:
            os.unlink(wav_path)

        self.assertEqual(window.dtype, np.float32)
        self.assertTrue(window.flags.writeable)
        self.assertTrue(window.flags.c_contiguous)
        self.assertEqual(window.shape[0], int(round(0.25 * sample_rate)))
        expected = samples[int(0.5 * sample_rate) : int(0.75 * sample_rate)]
        np.testing.assert_allclose(window, expected, atol=2 / 32767)

    def test_load_audio_window_past_eof_is_empty(self) -> None:
        sample_rate = 16000
        samples = np.zeros(sample_rate, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            _write_pcm_wav(wav_path, samples, sample_rate)
            window = load_audio_window(wav_path, sample_rate, 2.0, 1.0)
        finally:
            os.unlink(wav_path)

        self.assertEqual(window.size, 0)

    def test_load_audio_spans_caps_duration(self) -> None:
        sample_rate = 16000
        samples = np.arange(sample_rate * 4, dtype=np.float32) / float(sample_rate * 4)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name
        try:
            _write_pcm_wav(wav_path, samples, sample_rate)
            clip = load_audio_spans(
                wav_path,
                [(0.0, 1.0), (2.0, 3.5)],
                sample_rate,
                max_duration_s=1.5,
            )
        finally:
            os.unlink(wav_path)

        self.assertEqual(clip.shape[0], int(round(1.5 * sample_rate)))

    def test_extract_wav_window_copies_slice_without_full_decode(self) -> None:
        sample_rate = 16000
        samples = np.linspace(-0.9, 0.9, sample_rate * 3, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as src:
            src_path = src.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as dst:
            dst_path = dst.name
        try:
            _write_pcm_wav(src_path, samples, sample_rate)
            extract_wav_window(
                src_path,
                dst_path,
                sample_rate=sample_rate,
                start_s=1.0,
                duration_s=0.5,
            )
            extracted, extracted_sr = sf.read(dst_path, dtype="float32")
        finally:
            os.unlink(src_path)
            os.unlink(dst_path)

        self.assertEqual(extracted_sr, sample_rate)
        self.assertEqual(len(extracted), int(round(0.5 * sample_rate)))
        expected = samples[sample_rate : sample_rate + sample_rate // 2]
        np.testing.assert_allclose(extracted, expected, atol=2 / 32767)


class InProcessDecodeTest(unittest.TestCase):
    """Plain audio files are decoded without starting ffmpeg."""

    def setUp(self) -> None:
        try:
            import av  # noqa: F401
        except ImportError:
            self.skipTest("PyAV is not installed")
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.out = os.path.join(self.dir.name, "out.wav")

    def test_16k_mono_flac_comes_out_sample_for_sample(self) -> None:
        rng = np.random.default_rng(3)
        pcm = (rng.uniform(-0.5, 0.5, 16000 * 2) * 32767).astype(np.int16)
        source = os.path.join(self.dir.name, "take.flac")
        sf.write(source, pcm, 16000, subtype="PCM_16")

        self.assertTrue(decode_to_wav_in_process(source, self.out, sample_rate=16000))

        decoded, rate = sf.read(self.out, dtype="int16")
        self.assertEqual(rate, 16000)
        np.testing.assert_array_equal(decoded, pcm)

    def test_stereo_44k_wav_becomes_16k_mono(self) -> None:
        t = np.arange(44100 * 3) / 44100.0
        tone = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        source = os.path.join(self.dir.name, "clip.wav")
        sf.write(source, np.stack([tone, tone], axis=1), 44100, subtype="PCM_16")

        self.assertTrue(decode_to_wav_in_process(source, self.out, sample_rate=16000))

        info = sf.info(self.out)
        self.assertEqual((info.samplerate, info.channels, info.subtype), (16000, 1, "PCM_16"))
        self.assertAlmostEqual(info.frames / 16000, 3.0, delta=0.01)
        decoded, _rate = sf.read(self.out, dtype="float32")
        # Still the same tone at the same level.
        self.assertAlmostEqual(
            float(np.sqrt(np.mean(decoded[1600:-1600] ** 2))), 0.4 / np.sqrt(2), delta=0.01
        )

    def test_a_file_that_is_not_audio_is_left_to_ffmpeg(self) -> None:
        source = os.path.join(self.dir.name, "notes.txt")
        Path(source).write_text("not audio at all", encoding="utf8")

        self.assertFalse(decode_to_wav_in_process(source, self.out, sample_rate=16000))
        self.assertFalse(os.path.exists(self.out))

    def test_a_container_outside_the_checked_set_is_left_to_ffmpeg(self) -> None:
        # Only WAV, FLAC, MP3 and Ogg were compared with the ffmpeg program's output.
        pcm = np.zeros(16000, dtype=np.int16)
        source = os.path.join(self.dir.name, "take.aiff")
        sf.write(source, pcm, 16000, subtype="PCM_16", format="AIFF")

        self.assertFalse(decode_to_wav_in_process(source, self.out, sample_rate=16000))
        self.assertFalse(os.path.exists(self.out))

    def test_a_missing_file_is_left_to_ffmpeg(self) -> None:
        missing = os.path.join(self.dir.name, "missing.flac")
        self.assertFalse(decode_to_wav_in_process(missing, self.out, sample_rate=16000))
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
