"""Configuration for the HTTP transcription service."""

from __future__ import annotations

import os
from dataclasses import dataclass

from audio_intel.blas_threads import limit_blas_threads
from audio_intel.env_file import load_env_file

load_env_file()
# Before NumPy loads: its BLAS sizes the thread pool once, from the environment.
limit_blas_threads()


def _str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _bool(name: str, default: bool) -> bool:
    raw = _str(name, "").lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_str(name, str(default)))
    except ValueError:
        return default


def _strs(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _str(name, "")
    if not raw:
        return default
    out = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(out) if out else default


def _floats(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    raw = _str(name, "")
    if not raw:
        return default
    out: list[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            return default
    return tuple(out) if out else default


@dataclass(frozen=True)
class Config:
    """Resolved HTTP service configuration from environment variables."""

    model: str
    device: str
    compute_type: str
    beam_size: int
    cpu_threads: int
    whisper_parallel_workers: int
    # Windows of concurrent requests decoded in one call (1 = one at a time).
    whisper_batch_windows: int
    max_concurrent_requests: int
    max_queued_requests: int
    download_root: str
    forced_language: str | None
    lang_min_prob: float
    temperatures: tuple[float, ...]
    compression_ratio_threshold: float
    log_prob_threshold: float
    no_speech_threshold: float
    hallucination_silence_s: float
    # Post-decode hallucination filter (VAD coverage, text density, padding overrun).
    hallucination_filter: bool
    hallucination_min_coverage: float
    hallucination_max_no_speech_prob: float
    hallucination_max_no_speech_span_s: float
    hallucination_overrun_s: float
    # pyannote turns TF32 off for the whole process when it loads; this turns it back on.
    allow_tf32: bool
    # GPU stages take one of these tokens (0 = unlimited); CPU stages run free.
    gpu_parallel: int
    # Unload model groups other than Whisper after this long idle (UNLOAD_IDLE_MODELS=1).
    unload_idle_models: bool
    model_idle_ttl_s: float
    # Batch lane: separation jobs (POST ... separate=true) and where they live.
    separate_enabled: bool
    separate_embeddings: str
    separate_config: str | None
    separate_device: str
    batch_concurrent_jobs: int
    batch_queue_max: int
    jobs_dir: str
    jobs_result_ttl_h: float
    vad_threshold: float
    vad_min_speech_ms: int
    vad_min_silence_ms: int
    vad_speech_pad_ms: int
    vad_stream_block_s: float
    vad_use_onnx: bool
    max_chunk_s: float
    chunk_pad_s: float
    max_chunk_gap_s: float
    aed_enabled: bool
    aed_device: str
    # Local BEATs_strong_1 checkpoint; empty = download the published one into the cache.
    aed_checkpoint: str
    aed_overlap_s: float
    aed_smooth_s: float
    aed_batch_windows: int
    aed_min_score: float
    aed_top_k: int
    aed_merge_gap_s: float
    aed_min_duration_s: float
    aed_exclude_speech: bool
    aed_prompt_allowlist: tuple[str, ...]
    diarization_enabled: bool
    diarization_device: str
    diarization_pipeline_model: str
    diarization_embedding_model: str
    diarization_pipeline_workers: int
    diarization_embed_workers: int
    diarization_chunk_s: float
    diarization_chunk_overlap_s: float
    diarization_link_threshold: float
    diarization_link_min_speech_s: float
    hf_token: str | None
    port: int
    log_level: str
    # HTTP front: upload cap, worker threads for blocking handlers, uvicorn limits.
    max_upload_mb: int
    upload_dir: str
    http_threads: int
    http_limit_concurrency: int
    http_backlog: int
    http_keepalive_s: float
    # WhisperX CTC alignment (optional; gated by per-request `align` flag).
    alignment_enabled: bool
    alignment_device: str | None
    alignment_model: str | None
    alignment_interpolate_method: str
    alignment_language: str | None
    alignment_preload: tuple[str, ...]


@dataclass
class VADConfig:
    """Silero VAD thresholds."""

    sample_rate: int = 16000
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 400
    speech_pad_ms: int = 200
    # ONNX avoids loading PyTorch Silero in the same process as CUDA ctranslate2
    # Whisper — that mix segfaults (exit 139) right after VAD on some hosts.
    use_onnx: bool = True
    stream_block_s: float = 30.0


@dataclass
class AlignmentConfig:
    """WhisperX CTC alignment options."""

    enabled: bool = True
    device: str | None = None
    model: str | None = None
    interpolate_method: str = "nearest"


def load_config() -> Config:
    """Build server :class:`Config` from environment variables (after ``.env`` load)."""
    language = _str("ASR_LANGUAGE", "auto")
    forced = None if language.lower() in {"", "auto", "none"} else language
    download_root = _str("MODEL_CACHE_DIR", "/var/lib/whisper")
    hf_token_raw = _str("HF_TOKEN", "")

    return Config(
        model=_str("ASR_MODEL", "large-v3"),
        device=_str("ASR_DEVICE", "cuda"),
        compute_type=_str("ASR_COMPUTE_TYPE", "float16"),
        beam_size=_int("ASR_BEAM_SIZE", 5),
        cpu_threads=_int("ASR_CPU_THREADS", 2),
        whisper_parallel_workers=max(1, min(_int("ASR_PARALLEL_WORKERS", 1), 8)),
        whisper_batch_windows=max(1, min(_int("ASR_BATCH_WINDOWS", 8), 32)),
        max_concurrent_requests=max(1, min(_int("MAX_CONCURRENT_REQUESTS", 2), 64)),
        max_queued_requests=max(0, _int("MAX_QUEUED_REQUESTS", 8)),
        download_root=download_root,
        forced_language=forced,
        lang_min_prob=_float("ASR_LANGUAGE_MIN_CONFIDENCE", 0.5),
        temperatures=_floats("ASR_TEMPERATURES", (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)),
        compression_ratio_threshold=_float("ASR_MAX_COMPRESSION_RATIO", 2.4),
        log_prob_threshold=_float("ASR_MIN_LOG_PROB", -1.0),
        no_speech_threshold=_float("ASR_NO_SPEECH_THRESHOLD", 0.6),
        hallucination_silence_s=_float("ASR_SKIP_SILENCE_LONGER_THAN_S", 2.0),
        hallucination_filter=_bool("ASR_HALLUCINATION_FILTER", True),
        hallucination_min_coverage=_float("ASR_MIN_SPEECH_COVERAGE", 0.3),
        hallucination_max_no_speech_prob=_float("ASR_MAX_NO_SPEECH_PROB", 0.8),
        hallucination_max_no_speech_span_s=_float("ASR_MAX_NO_SPEECH_SPAN_S", 1.0),
        hallucination_overrun_s=_float("ASR_SEGMENT_OVERRUN_S", 0.5),
        allow_tf32=_bool("TORCH_ALLOW_TF32", False),
        gpu_parallel=max(0, min(_int("GPU_PARALLEL", 2), 16)),
        unload_idle_models=_bool("UNLOAD_IDLE_MODELS", False),
        model_idle_ttl_s=max(1.0, _float("MODEL_IDLE_TTL_S", 600.0)),
        separate_enabled=_bool("SEPARATE_ENABLED", True),
        separate_embeddings=_str("SEPARATE_EMBEDDINGS", "wespeaker"),
        separate_config=_str("SEPARATE_CONFIG", "") or None,
        separate_device=_str("SEPARATE_DEVICE", "") or _str("ASR_DEVICE", "cuda"),
        batch_concurrent_jobs=max(1, min(_int("BATCH_CONCURRENT_JOBS", 1), 4)),
        batch_queue_max=max(0, _int("BATCH_QUEUE_MAX", 8)),
        jobs_dir=_str("JOBS_DIR", "./data/jobs"),
        jobs_result_ttl_h=max(0.1, _float("JOBS_RESULT_TTL_H", 24.0)),
        vad_threshold=_float("VAD_SPEECH_THRESHOLD", 0.5),
        vad_min_speech_ms=_int("VAD_MIN_SPEECH_MS", 250),
        vad_min_silence_ms=_int("VAD_MIN_SILENCE_MS", 400),
        vad_speech_pad_ms=_int("VAD_SPEECH_PAD_MS", 200),
        vad_stream_block_s=_float("VAD_STREAM_BLOCK_S", 30.0),
        # Default ONNX: PyTorch Silero + CUDA ctranslate2 Whisper segfaults on some GPUs.
        vad_use_onnx=_bool("VAD_USE_ONNX", True),
        max_chunk_s=_float("VAD_MAX_CHUNK_S", 28.0),
        chunk_pad_s=_float("VAD_CHUNK_PAD_S", 0.2),
        max_chunk_gap_s=_float("VAD_MAX_CHUNK_GAP_S", 0.0),
        aed_enabled=_bool("SOUND_EVENTS_ENABLED", True),
        # Same default as the other stages; the detector falls back to CPU by itself
        # when no GPU is visible.
        aed_device=_str("SOUND_EVENTS_DEVICE", "cuda"),
        aed_checkpoint=_str("SOUND_EVENTS_CHECKPOINT", ""),
        aed_overlap_s=max(0.0, min(_float("SOUND_EVENTS_OVERLAP_S", 1.0), 5.0)),
        aed_smooth_s=max(0.0, _float("SOUND_EVENTS_SMOOTH_S", 0.2)),
        aed_batch_windows=max(1, min(_int("SOUND_EVENTS_BATCH_WINDOWS", 16), 256)),
        aed_min_score=_float("SOUND_EVENTS_MIN_SCORE", 0.3),
        aed_top_k=_int("SOUND_EVENTS_TOP_K", 3),
        aed_merge_gap_s=_float("SOUND_EVENTS_MERGE_GAP_S", 0.2),
        aed_min_duration_s=_float("SOUND_EVENTS_MIN_DURATION_S", 0.1),
        aed_exclude_speech=_bool("SOUND_EVENTS_EXCLUDE_SPEECH", True),
        aed_prompt_allowlist=_strs("SOUND_EVENTS_PROMPT_ALLOWLIST", ()),
        diarization_enabled=_bool("SPEAKERS_ENABLED", False),
        diarization_device=_str("SPEAKERS_DEVICE", "cuda"),
        diarization_pipeline_model=_str(
            "SPEAKERS_PIPELINE_MODEL", "pyannote/speaker-diarization-community-1"
        ),
        diarization_embedding_model=_str(
            "SPEAKERS_EMBEDDING_MODEL", "pyannote/speaker-diarization-community-1/embedding"
        ),
        diarization_pipeline_workers=max(1, min(_int("SPEAKERS_PARALLEL_WORKERS", 1), 4)),
        diarization_embed_workers=max(1, min(_int("SPEAKERS_EMBED_WORKERS", 1), 8)),
        diarization_chunk_s=_float("SPEAKERS_CHUNK_S", 600.0),
        diarization_chunk_overlap_s=_float("SPEAKERS_CHUNK_OVERLAP_S", 30.0),
        # community-1 space; equals 0.75 of 1.x pyannote/embedding at the same
        # false-accept rate (calibrated on labeled speakers, 2026-09-25).
        diarization_link_threshold=_float("SPEAKERS_LINK_THRESHOLD", 0.84),
        diarization_link_min_speech_s=_float("SPEAKERS_LINK_MIN_SPEECH_S", 0.5),
        hf_token=hf_token_raw or None,
        port=_int("AUDIO_INTEL_PORT", 8080),
        log_level=_str("LOG_LEVEL", "INFO"),
        max_upload_mb=max(0, _int("MAX_UPLOAD_MB", 4096)),
        upload_dir=_str("UPLOAD_DIR", "")
        or os.path.join(_str("JOBS_DIR", "./data/jobs"), "uploads"),
        http_threads=max(4, min(_int("HTTP_THREADS", 40), 1024)),
        http_limit_concurrency=max(0, _int("HTTP_LIMIT_CONCURRENCY", 0)),
        http_backlog=max(16, _int("HTTP_BACKLOG", 2048)),
        http_keepalive_s=max(1.0, _float("HTTP_KEEPALIVE_S", 5.0)),
        alignment_enabled=_bool("WORD_ALIGN_ENABLED", False),
        alignment_device=_str("WORD_ALIGN_DEVICE", "") or None,
        alignment_model=_str("WORD_ALIGN_MODEL", "") or None,
        alignment_interpolate_method=_str("WORD_ALIGN_INTERPOLATE_METHOD", "nearest"),
        alignment_language=_str("WORD_ALIGN_LANGUAGE", "") or None,
        alignment_preload=_strs("WORD_ALIGN_PRELOAD", ()),
    )
