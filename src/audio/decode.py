"""Audio decoding helpers: libsndfile windows over prepared WAVs, ffmpeg otherwise."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger("audio-intel")

# Whisper / Silero VAD both operate on 16 kHz mono PCM.
SAMPLE_RATE = 16000

# Copy WAV slices in bounded blocks so a 10-minute diarization window never
# becomes a single ~40 MB float32 array in the Python process.
_WAV_COPY_BLOCK_S = 10.0


def probe_media_duration(path: str) -> float:
    """Return media duration in seconds via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


#: Containers (FFmpeg demuxer names) the in-process decode takes; see below.
_IN_PROCESS_FORMATS = frozenset({"wav", "flac", "mp3", "ogg"})


def decode_to_wav_in_process(
    source_path: str | Path, output_path: str | Path, *, sample_rate: int
) -> bool:
    """Decode a plain audio file into a mono 16-bit WAV with the FFmpeg libraries (PyAV).

    Starting ``ffprobe`` and ``ffmpeg`` costs 60 ms or more per file whatever its
    length, which is most of the work on a two-second clip. PyAV decodes and resamples
    with the same libraries inside this process in a few milliseconds.

    Only a WAV, FLAC, MP3 or Ogg file that is one audio stream and nothing else is
    taken: for those the result is sample for sample what the ``ffmpeg`` program
    writes (checked at several rates and channel counts). MP4 / M4A is left out, where
    the program also trims the encoder's padding and this decode comes out up to
    23 ms longer. Anything else, a decode error, an empty result or a missing PyAV
    returns ``False`` with no output left behind, and the caller starts the ``ffmpeg``
    program as before: it picks among several streams and can be stopped on a
    timeout, which a decode inside the process cannot.
    """
    try:
        import av
    except ImportError:
        return False

    output_path = Path(output_path)
    frames_written = 0
    try:
        with av.open(str(source_path), mode="r") as container:
            streams = list(container.streams)
            if len(streams) != 1 or streams[0].type != "audio":
                return False
            if container.format.name not in _IN_PROCESS_FORMATS:
                return False
            resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
            with sf.SoundFile(
                str(output_path), mode="w", samplerate=sample_rate, channels=1, subtype="PCM_16"
            ) as out:
                for frame in container.decode(streams[0]):
                    frames_written += _write_resampled(out, resampler.resample(frame))
                frames_written += _write_resampled(out, resampler.resample(None))
    except Exception as exc:  # noqa: BLE001 — any failure falls back to the ffmpeg program
        log.debug("In-process decode of %s failed: %s", source_path, exc)
        frames_written = 0
    if frames_written <= 0:
        output_path.unlink(missing_ok=True)
        return False
    return True


def _write_resampled(out: sf.SoundFile, frames: object) -> int:
    """Append resampler output (a frame, a list of frames or nothing) to ``out``."""
    if frames is None:
        return 0
    written = 0
    for frame in frames if isinstance(frames, list | tuple) else [frames]:
        if frame is None:
            continue
        samples = frame.to_ndarray().reshape(-1)
        out.write(samples)
        written += int(samples.shape[0])
    return written


def _as_writable_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Return C-contiguous writable mono float32 (required by ctranslate2)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    if audio.ndim != 1:
        audio = np.reshape(audio, -1)
    if not audio.flags.c_contiguous or not audio.flags.writeable:
        return np.array(audio, dtype=np.float32, copy=True, order="C")
    return audio


def _read_wav_window(
    path: str, sample_rate: int, start_s: float, duration_s: float
) -> np.ndarray | None:
    """Read a PCM WAV slice via libsndfile, or ``None`` to fall back to ffmpeg."""
    start_frame = int(round(start_s * sample_rate))
    n_frames = int(round(duration_s * sample_rate))
    if n_frames < 1:
        return np.array([], dtype=np.float32)
    try:
        with sf.SoundFile(path) as handle:
            if handle.samplerate != sample_rate:
                return None
            if start_frame >= handle.frames:
                return np.array([], dtype=np.float32)
            handle.seek(start_frame)
            n = min(n_frames, max(handle.frames - start_frame, 0))
            if n < 1:
                return np.array([], dtype=np.float32)
            audio = handle.read(n, dtype="float32", always_2d=False)
    except (OSError, RuntimeError, ValueError):
        return None
    if getattr(audio, "size", 0) == 0:
        return np.array([], dtype=np.float32)
    return _as_writable_mono_float32(audio)


def _load_audio_window_ffmpeg(
    path: str, sample_rate: int, start_s: float, duration_s: float
) -> np.ndarray:
    """Decode a slice through ffmpeg stdout (used when the file is not a matching WAV)."""
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_s:.6f}",
                "-i",
                path,
                "-t",
                f"{duration_s:.6f}",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return np.array([], dtype=np.float32)
    if result.returncode != 0 or not result.stdout:
        return np.array([], dtype=np.float32)
    # Copy: np.frombuffer is read-only; ctranslate2/faster-whisper segfaults on
    # non-writable float32 views (exit 139) when used as Whisper chunk input.
    pcm = result.stdout
    del result
    audio = np.frombuffer(pcm, dtype=np.float32).copy()
    del pcm
    return audio


def load_audio_window(path: str, sample_rate: int, start_s: float, duration_s: float) -> np.ndarray:
    """Decode a mono float32 slice without loading the full file into memory.

    Prepared workspace WAVs are read with libsndfile (seek + slice) so ffmpeg is
    not spawned and stdout is not buffered as a second copy of the PCM. Returns
    an empty array at/past EOF or for sub-sample windows. ffmpeg seeks past the
    end of short clips can hang for a long time; a timeout turns that into an
    empty read so VAD/AED loops can terminate.
    """
    if duration_s <= 0 or start_s < 0:
        return np.array([], dtype=np.float32)
    # One PCM float32 sample; shorter requests are noise and can hang ffmpeg.
    if duration_s * sample_rate < 1.0:
        return np.array([], dtype=np.float32)
    wav = _read_wav_window(path, sample_rate, start_s, duration_s)
    if wav is not None:
        return wav
    return _load_audio_window_ffmpeg(path, sample_rate, start_s, duration_s)


def load_audio_spans(
    path: str,
    spans: list[tuple[float, float]],
    sample_rate: int,
    *,
    max_duration_s: float | None = None,
) -> np.ndarray:
    """Concatenate time spans from disk without decoding the rest of the file.

    Used for speaker embeddings: at most ``max_duration_s`` of speech per
    speaker (typically 30 s), not the whole recording.
    """
    if not spans:
        return np.array([], dtype=np.float32)

    budget = max_duration_s if max_duration_s is not None and max_duration_s > 0 else None
    chunks: list[np.ndarray] = []

    wav = _try_open_matching_wav(path, sample_rate)
    try:
        for start, end in spans:
            take = max(0.0, end - start)
            if take <= 0:
                continue
            if budget is not None:
                take = min(take, budget)
                if take <= 0:
                    break
            if wav is not None:
                piece = _read_open_wav_window(wav, sample_rate, start, take)
            else:
                piece = load_audio_window(path, sample_rate, start, take)
            if piece.size:
                chunks.append(piece)
                if budget is not None:
                    budget -= take
    finally:
        if wav is not None:
            wav.close()

    if not chunks:
        return np.array([], dtype=np.float32)
    return _as_writable_mono_float32(np.concatenate(chunks))


def _try_open_matching_wav(path: str, sample_rate: int) -> sf.SoundFile | None:
    try:
        handle = sf.SoundFile(path)
    except (OSError, RuntimeError, ValueError):
        return None
    if handle.samplerate != sample_rate:
        handle.close()
        return None
    return handle


def _read_open_wav_window(
    handle: sf.SoundFile, sample_rate: int, start_s: float, duration_s: float
) -> np.ndarray:
    start_frame = int(round(start_s * sample_rate))
    n_frames = int(round(duration_s * sample_rate))
    if n_frames < 1 or start_frame >= handle.frames:
        return np.array([], dtype=np.float32)
    handle.seek(max(start_frame, 0))
    n = min(n_frames, max(handle.frames - max(start_frame, 0), 0))
    if n < 1:
        return np.array([], dtype=np.float32)
    audio = handle.read(n, dtype="float32", always_2d=False)
    if getattr(audio, "size", 0) == 0:
        return np.array([], dtype=np.float32)
    return _as_writable_mono_float32(audio)


def extract_wav_window(
    source_path: str | Path,
    output_path: str | Path,
    *,
    sample_rate: int,
    start_s: float,
    duration_s: float,
) -> None:
    """Write a mono PCM WAV slice to ``output_path`` without a full-file float32 buffer.

    Matching WAV sources are copied in ``_WAV_COPY_BLOCK_S`` blocks via libsndfile.
    Other containers fall back to ffmpeg writing the file directly (no Python PCM).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if duration_s <= 0 or start_s < 0:
        raise ValueError("extract_wav_window requires start_s >= 0 and duration_s > 0")
    if _extract_wav_window_soundfile(
        str(source_path), str(output_path), sample_rate, start_s, duration_s
    ):
        return
    _extract_wav_window_ffmpeg(str(source_path), str(output_path), sample_rate, start_s, duration_s)


def _extract_wav_window_soundfile(
    source_path: str,
    output_path: str,
    sample_rate: int,
    start_s: float,
    duration_s: float,
) -> bool:
    start_frame = int(round(start_s * sample_rate))
    n_frames = int(round(duration_s * sample_rate))
    if n_frames < 1:
        return False
    try:
        with sf.SoundFile(source_path) as src:
            if src.samplerate != sample_rate:
                return False
            if start_frame >= src.frames:
                return False
            src.seek(start_frame)
            remaining = min(n_frames, src.frames - start_frame)
            block = max(int(round(_WAV_COPY_BLOCK_S * sample_rate)), sample_rate)
            with sf.SoundFile(
                output_path,
                mode="w",
                samplerate=sample_rate,
                channels=1,
                subtype="PCM_16",
            ) as dst:
                while remaining > 0:
                    n = min(block, remaining)
                    data = src.read(n, dtype="float32", always_2d=False)
                    if getattr(data, "size", 0) == 0:
                        break
                    if getattr(data, "ndim", 1) > 1:
                        data = np.mean(data, axis=1, dtype=np.float32)
                    dst.write(data)
                    remaining -= len(data)
    except (OSError, RuntimeError, ValueError):
        return False
    return Path(output_path).is_file() and Path(output_path).stat().st_size > 0


def _extract_wav_window_ffmpeg(
    source_path: str,
    output_path: str,
    sample_rate: int,
    start_s: float,
    duration_s: float,
) -> None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_s:.6f}",
            "-i",
            source_path,
            "-t",
            f"{duration_s:.6f}",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            output_path,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed to extract WAV window from {source_path}:\n{proc.stderr}"
        )
