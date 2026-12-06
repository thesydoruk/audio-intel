# audio-intel

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/thesydoruk/audio-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/thesydoruk/audio-intel/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

An HTTP service that turns an audio or video file into a timeline: who said what and when,
in which language, plus non-speech sounds (applause, gunshots, music, …) on the same time
axis. It speaks the OpenAI transcription API, so existing clients work unchanged, and adds
speaker diarization, speaker voice vectors, sound events and word-level alignment on top.

| Stage           | Technology                 | What you get                                        |
| --------------- | -------------------------- | --------------------------------------------------- |
| ASR             | faster-whisper             | Text with timestamps, per-chunk language detection  |
| Alignment       | WhisperX CTC               | Precise word-level timestamps                       |
| Diarization     | pyannote 4.x (community-1) | `speaker_id` on each speech segment, speaker roster |
| Speaker vectors | WeSpeaker (community-1)    | A 256-d voice embedding per speaker                 |
| Sound events    | BEATs / AudioSet strong    | Non-speech events with labels and scores            |

Input: anything ffmpeg can decode (wav, mp3, m4a, ogg, mp4, mov, …). One file per request.

The same package also does **speaker separation**: one recording becomes a clean 48 kHz track
per speaker plus a background track (music, effects), sample-aligned with the master, for
dubbing and per-speaker ASR. It runs through the service as a background job that also
transcribes every speaker track ([`separate=true`](#post-v1audiotranscriptions-with-separatetrue);
see [docs/separate/USAGE.md](docs/separate/USAGE.md)).

| Stage (separation) | Technology                               | What you get                                                                         |
| ------------------ | ---------------------------------------- | ------------------------------------------------------------------------------------ |
| Speech / bed       | BS-RoFormer + gated bed                  | Vocals stem + background: the mix where nobody speaks, the instrumental under speech |
| Speakers           | Nemotron-3 diarization on the vocals     | Speaker turns and overlap regions; no voice samples or cast list needed              |
| Overlaps           | MossFormer2 + voice profiles of the file | Each overlapped speaker extracted to their own track                                 |

## Contents

- [Choose how to install](#choose-how-to-install)
- [Install](#install) — [Docker](#docker-one-command) · [Docker Compose](#docker-compose) · [Local Python](#local-python)
- [Enable speaker diarization](#enable-speaker-diarization)
- [Uninstall](#uninstall)
- [Upgrade](#upgrade)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Development](#development) · [Releases](#releases) · [License](#license)

## Choose how to install

| Way                                        | Pick it when                                                | You need                               |
| ------------------------------------------ | ----------------------------------------------------------- | -------------------------------------- |
| [Docker, one command](#docker-one-command) | You just want the service running on a GPU host             | Docker + NVIDIA Container Toolkit      |
| [Docker Compose](#docker-compose)          | You want settings in a `.env` file, or to build from source | The above + a clone of this repository |
| [Local Python](#local-python)              | You develop audio-intel or cannot use Docker                | Python 3.10+, ffmpeg, (CUDA for GPU)   |

**Hardware.** An NVIDIA GPU is strongly recommended: Whisper `large-v3` in float16 needs about
4.5 GB of VRAM per copy, and diarization adds about 2 GB. CPU works too (see
[CPU-only](#cpu-only)), but expect transcription to run many times slower than on a GPU.
The Docker image and the `cu128` torch index below cover every card from Ampere to Blackwell
(RTX 50xx).

**Disk.** The Docker image is about 6 GB to download (13 GB unpacked). Models are downloaded
on first use into a cache that survives restarts: Whisper `large-v3` about 3 GB, pyannote a few hundred MB,
the sound-event model (BEATs) 364 MB, the separation models (BS-RoFormer 640 MB, MossFormer2
670 MB, Nemotron-3 diarization 400 MB) on the first separation job. Each job keeps its input, tracks (24-bit 48 kHz WAVs, so a few hundred MB
per hour of audio) and stage cache in `JOBS_DIR` until `JOBS_RESULT_TTL_H` expires.

## Install

### Docker (one command)

No clone needed. First check that Docker can see your GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

If that prints your GPU, start the service:

```bash
docker run -d --name audio-intel --gpus all --restart unless-stopped \
  -p 8080:8080 \
  -v audio-intel-models:/var/lib/whisper \
  -v audio-intel-jobs:/var/lib/jobs \
  -e HF_HOME=/var/lib/whisper -e TORCH_HOME=/var/lib/whisper/torch \
  -e JOBS_DIR=/var/lib/jobs \
  ghcr.io/thesydoruk/audio-intel:3.2.0
```

The named volumes keep downloaded models (Whisper, pyannote, BEATs, the separation models) and separation
jobs across restarts and upgrades. On the first start
the container downloads Whisper before it answers, so give it a few minutes, then check:

```bash
curl http://localhost:8080/health
```

```json
{"status": "ok", "version": "3.2.0", "model": "large-v3", "diarization_enabled": false,
 "speaker_embedding_model": null, "alignment_enabled": false}
```

Transcribe a file:

```bash
curl -F "file=@interview.mp4" http://localhost:8080/v1/audio/transcriptions
```

Diarization is off by default because its models are gated on Hugging Face — see
[Enable speaker diarization](#enable-speaker-diarization). Any setting from
[`.env.example`](.env.example) can be passed with `-e NAME=value`.

### Docker Compose

```bash
git clone https://github.com/thesydoruk/audio-intel.git
cd audio-intel
cp .env.example .env          # edit it: model, devices, diarization, …
docker compose up -d          # pulls ghcr.io/thesydoruk/audio-intel
docker compose logs -f        # watch the first-start model download
curl http://localhost:8080/health
```

Models are cached in `./data/whisper`, separation jobs in `./data/jobs`
(override with `MODEL_CACHE_HOST_DIR` / `JOBS_HOST_DIR`). Pin another
release with `AUDIO_INTEL_VERSION=x.y.z` in `.env`.

To build the image from your checkout instead of pulling it (about 10 minutes):

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
```

### Local Python

Needs Python 3.10+ and `ffmpeg` / `ffprobe` on `PATH`.

```bash
# Linux / macOS
./scripts/setup.sh
./scripts/run.sh
```

```powershell
# Windows
.\scripts\setup.ps1
.\scripts\run.ps1
```

`setup` creates `.venv`, installs the service with its dev tools and WhisperX alignment,
registers the pre-commit hook, and copies `.env.example` → `.env`. Re-running it is safe.

pip picks the default `torch` wheel for your platform: CUDA on Linux, **CPU-only on Windows**.
For a GPU build on Windows (or a specific CUDA version), point `setup` at the PyTorch index
first:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu128 ./scripts/setup.sh
```

```powershell
$env:TORCH_INDEX = "https://download.pytorch.org/whl/cu128"; .\scripts\setup.ps1
```

Locally, `MODEL_CACHE_DIR` in `.env` decides where models go (default `./data/whisper`).

### CPU-only

Set these (in `.env`, or `-e` flags without `--gpus` for Docker):

```bash
ASR_DEVICE=cpu
ASR_COMPUTE_TYPE=int8
SOUND_EVENTS_DEVICE=cpu
SPEAKERS_DEVICE=cpu
ASR_CPU_THREADS=8          # roughly your physical core count
```

A smaller model (`ASR_MODEL=small` or `medium`) keeps CPU transcription usable.

## Enable speaker diarization

pyannote's models are free but gated: Hugging Face must know who downloads them.

1. Sign in to Hugging Face and open
   [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
   Accept the conditions (CC-BY-4.0) on that page.

1. Create a **read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   with the same account.

1. Turn diarization on and pass the token:

   ```bash
   # Docker: add to the docker run command
   -e SPEAKERS_ENABLED=1 -e HF_TOKEN=hf_xxx

   # Compose / local: in .env
   SPEAKERS_ENABLED=1
   HF_TOKEN=hf_xxx
   ```

1. Restart and check that `/health` shows `"diarization_enabled": true` and a
   `speaker_embedding_model`.

1. Ask for speakers per request with `diarize=true`:

   ```bash
   curl -F "file=@interview.mp4" -F "diarize=true" http://localhost:8080/v1/audio/transcriptions
   ```

The diarization models load lazily on the first `diarize=true` request, so that one request
takes a few extra seconds. If the token cannot fetch them, the request still returns its
transcript, only without `speaker_id`, and the log says why. Every later `diarize=true`
request retries the load, so once the terms are accepted no restart is needed.

Separation jobs (`separate=true`) need `HF_TOKEN` too: their diarization model (Nemotron-3) is
not gated, but the voice profiles that keep speakers apart come from the embedding model of
the same gated pyannote repository. With `SPEAKERS_ENABLED=1` a job borrows the service's
loaded embedding model, and the job's `speakers` roster gets embeddings. With
`SPEAKERS_ENABLED=0` the job loads its own copy, and the roster has no `embedding`.

## Uninstall

**Docker (one command)** — remove the container and image; add the volume line to also
delete the downloaded models:

```bash
docker rm -f audio-intel
docker rmi ghcr.io/thesydoruk/audio-intel:3.2.0
docker volume rm audio-intel-models audio-intel-jobs   # models and jobs (optional)
```

**Docker Compose** — from the clone:

```bash
docker compose down --rmi all                       # container, network and image
rm -rf data/whisper/* data/jobs/*                   # models and jobs (optional)
```

If you built locally, add `-f docker-compose.build.yml` to the `down` command so the
`audio-intel:local` image is removed too.

**Local Python** — undo `setup` (virtual environment, pre-commit hook, caches):

```bash
./scripts/uninstall.sh            # keeps models and .env
./scripts/uninstall.sh --purge    # also deletes data/whisper and .env
```

```powershell
.\scripts\uninstall.ps1
.\scripts\uninstall.ps1 -Purge
```

A local install keeps Whisper in `MODEL_CACHE_DIR`, but pyannote goes to the Hugging Face
cache (`~/.cache/huggingface/hub`) unless `HF_HOME` is set. To reclaim that space too,
delete its `models--pyannote--*` directories.

## Upgrade

Pull the new tag and recreate the container; model volumes are reused:

```bash
docker pull ghcr.io/thesydoruk/audio-intel:<version>
docker rm -f audio-intel      # then re-run the docker run command with the new tag
# Compose: set AUDIO_INTEL_VERSION=<version> in .env, then
docker compose pull && docker compose up -d
```

Read the [release notes](https://github.com/thesydoruk/audio-intel/releases) first. In
particular, **2.0.0 changed the speaker embedding model**: 1.x vectors (512-d) are not
comparable with 2.x vectors (256-d), so any stored vectors must be re-embedded or dropped
(see [Speaker embedding models](#speaker-embedding-models)).

## Configuration

Settings come from environment variables or a `.env` file; **real environment variables win**
over `.env`. Every variable is documented with its values and effect in
[`.env.example`](.env.example). The ones you are most likely to change:

| Variable                   | Default     | What it changes                                                                                                  |
| -------------------------- | ----------- | ---------------------------------------------------------------------------------------------------------------- |
| `ASR_MODEL`                | `large-v3`  | Whisper size: `large-v3-turbo` is much faster at slightly lower quality                                          |
| `ASR_LANGUAGE`             | `auto`      | Force one language (`uk`, `en`, …) instead of detecting per chunk                                                |
| `ASR_HALLUCINATION_FILTER` | `1`         | Drop decoded text that no VAD speech backs (music, padding); see `.env.example`                                  |
| `ASR_DEVICE`               | `cuda`      | `cpu` to run without a GPU (pair with `ASR_COMPUTE_TYPE=int8`)                                                   |
| `MAX_CONCURRENT_REQUESTS`  | `2`         | Requests processed at once (1–64); the rest wait in line. See [Many short files](#many-short-files)              |
| `GPU_PARALLEL`             | `2`         | Model stages allowed on the GPU at once (0 = unlimited); batch waits behind interactive                          |
| `UNLOAD_IDLE_MODELS`       | `0`         | Unload diarization / embeddings / sound events / alignment / separation after `MODEL_IDLE_TTL_S` idle            |
| `SEPARATE_ENABLED`         | `1`         | Accept separation jobs (`separate=true`); `BATCH_CONCURRENT_JOBS`, `BATCH_QUEUE_MAX`, `JOBS_DIR`                 |
| `SEPARATE_EMBEDDINGS`      | `wespeaker` | Voice model of the separation pipeline: `wespeaker` reuses the service's, `speechbrain_ecapa` loads a second one |
| `JOBS_RESULT_TTL_H`        | `24`        | Hours a finished job's tracks and result are kept                                                                |
| `MAX_QUEUED_REQUESTS`      | `8`         | Requests allowed to wait; beyond that the server answers `503`                                                   |
| `MAX_UPLOAD_MB`            | `4096`      | Largest upload; past it the answer is `413` (0 = no limit)                                                       |
| `HTTP_LIMIT_CONCURRENCY`   | `0`         | Open connections served at once, `503` past it (0 = no limit); also `HTTP_BACKLOG`, `HTTP_KEEPALIVE_S`           |
| `ASR_PARALLEL_WORKERS`     | `1`         | Whisper decode workers per request: faster on long files, a little more VRAM                                     |
| `ASR_BATCH_WINDOWS`        | `8`         | Whisper windows of concurrent requests decoded in one call (1 = each on its own)                                 |
| `SPEAKERS_ENABLED`         | `0`         | Load diarization (needs `HF_TOKEN`, see above)                                                                   |
| `SOUND_EVENTS_ENABLED`     | `1`         | Allow sound events (BEATs loads on the first `sound_events=true` request)                                        |
| `WORD_ALIGN_ENABLED`       | `0`         | Load WhisperX CTC alignment models                                                                               |
| `AUDIO_INTEL_PORT`         | `8080`      | HTTP port                                                                                                        |

Whisper, the alignment model and the sound-event model are each loaded once and shared by
all requests, so more requests at once cost working memory, not more copies of the weights.
Whisper runs `MAX_CONCURRENT_REQUESTS × ASR_PARALLEL_WORKERS` CTranslate2 decode workers on
its one copy, but never more than `GPU_PARALLEL` (a decode holds a GPU token) and never more
than 8. `SPEAKERS_PARALLEL_WORKERS` / `SPEAKERS_EMBED_WORKERS` still multiply by
`MAX_CONCURRENT_REQUESTS` as separate diarization model copies.

### Many short files

A two-second clip costs almost as much as a ten-second one: Whisper encodes a full 30 s
window either way, and every stage has a fixed price per request. Throughput on short files
comes from running many requests at once, and the service is built to make that cheap:

- A plain audio file (WAV, FLAC, MP3 or Ogg with a single audio stream) is decoded inside
  the process, without starting `ffprobe` and `ffmpeg`; the samples are the same.
- Whisper windows of requests that arrive together are decoded in one call
  (`ASR_BATCH_WINDOWS`), and so are their sound-event windows
  (`SOUND_EVENTS_BATCH_WINDOWS`). Nothing waits on a timer: a lone request runs at once, and
  batches form only from what queued while the previous call was on the GPU. Whisper windows
  are shared for requests with `align=true`; without it Whisper makes the word timestamps
  itself and keeps each window's encoder pass to itself.
- A request holds a GPU token only while a model is running for it, so the CPU work of one
  request (decoding, VAD, word grouping) overlaps the GPU work of another.
- NumPy's BLAS runs on one thread when the models are on a GPU (`BLAS_THREADS`). At its
  default it keeps a thread per core spinning after every small matrix product, which on a
  32-core host cost a fifth of the throughput once requests overlapped.

Send one file per request, many requests in parallel, and raise the two limits together:
`MAX_CONCURRENT_REQUESTS` to the number of files you send at once, `GPU_PARALLEL` to how many
model calls the card should run side by side. `MAX_QUEUED_REQUESTS` bounds how many more may
wait.

Measured on one RTX 5090 with `large-v3` (float16) on voice takes of 0.5–10 s, each request
with `language=en align=true sound_events=true`:

| `MAX_CONCURRENT_REQUESTS` / `GPU_PARALLEL` | Requests in flight | Files per second | VRAM in use |
| ------------------------------------------ | ------------------ | ---------------- | ----------- |
| 2 / 2 (defaults)                           | 1                  | 6                | 7 GB        |
| 2 / 2 (defaults)                           | 8                  | 9                | 7 GB        |
| 16 / 4                                     | 16                 | 13               | 8.5 GB      |
| 32 / 4                                     | 32                 | 13               | 9.5 GB      |

Past `GPU_PARALLEL=4` the card is busy and more requests in flight only wait longer. The
recognised text does not depend on the load: over 2,905 takes the word error rate was the
same with shared Whisper calls, without them (`ASR_BATCH_WINDOWS=1`) and with two requests at
a time. As between any two runs, about one file in a hundred (a laugh or a grunt for the most
part) comes out with a different word where two readings score almost the same.

Variable groups:

| Prefix                                                                       | Purpose                                                  |
| ---------------------------------------------------------------------------- | -------------------------------------------------------- |
| `AUDIO_INTEL_*`                                                              | HTTP port                                                |
| `LOG_LEVEL`                                                                  | Log level                                                |
| `MAX_*_REQUESTS`                                                             | Parallel HTTP requests and queue length                  |
| `ASR_*`                                                                      | Model, device, decode, parallel workers                  |
| `BLAS_THREADS`                                                               | Threads of NumPy's BLAS (`auto`: 1 on a GPU)             |
| `MODEL_CACHE_DIR`                                                            | Model cache (HF + faster-whisper)                        |
| `HF_TOKEN`                                                                   | Hugging Face token for pyannote                          |
| `VAD_*`                                                                      | Silero VAD and chunk splitting                           |
| `SOUND_EVENTS_*`                                                             | BEATs — sound events                                     |
| `SPEAKERS_*`                                                                 | pyannote — speakers + embeddings                         |
| `WORD_ALIGN_*`                                                               | WhisperX CTC alignment                                   |
| `GPU_PARALLEL`, `UNLOAD_IDLE_MODELS`, `MODEL_IDLE_TTL_S`, `TORCH_ALLOW_TF32` | GPU sharing, idle unload, TF32                           |
| `SEPARATE_*`                                                                 | Separation jobs: on/off, embeddings, YAML config, device |
| `BATCH_*`, `JOBS_*`                                                          | Batch lane size and queue, job storage and retention     |

`SEPARATE_CONFIG` points at a YAML with the settings of
[`src/separate/default.yaml`](src/separate/default.yaml) jobs should change (only the keys it
lists; the rest keep their defaults); `SEPARATE_DEVICE` defaults to `ASR_DEVICE`.

`MODEL_CACHE_HOST_DIR`, `JOBS_HOST_DIR`, `AUDIO_INTEL_VERSION` and
`CUDA_VISIBLE_DEVICES` are read only by Docker Compose, not by the Python app.

## HTTP API

### `GET /health`

Liveness probe. Returns `status`, `version`, `model`, flags for enabled capabilities, and
`speaker_embedding_model` when diarization is enabled, plus what the process holds, for an
outside scheduler:

- `requests`: `in_flight`, `queued`, `max`, `queue_max`.
- `gpu_tokens`: `in_use`, `waiting`, `max` (`GPU_PARALLEL`).
- `batching`: for `whisper` and `sound_events`, the model calls shared by concurrent requests
  so far: `batches` (calls), `items` (windows in them), `queued`. `items / batches` is the
  mean batch size.
- `batch` (when `SEPARATE_ENABLED=1`): `running`, `queued`, `max`, `queue_max` of the job lane
  and `jobs` counts by status.
- `models.groups`: per group (`asr`, `diarization`, `speaker_embedding`, `sound_events`,
  `alignment`, `separation`) whether it is `resident`, `in_use`, its `idle_s`, and load/unload
  counts;
  `models.unload_idle` and `idle_ttl_s` echo `UNLOAD_IDLE_MODELS` / `MODEL_IDLE_TTL_S`.
- `gpu`: device name, device-wide `vram_used_mb` / `vram_total_mb` (every process on the
  card) and this process's `torch_reserved_mb`; `null` without CUDA.

### `POST /v1/audio/transcriptions`

OpenAI-compatible multipart endpoint. **One file per request.**

| Field                              | Default        | Description                          |
| ---------------------------------- | -------------- | ------------------------------------ |
| `file`                             | —              | Audio/video file (required)          |
| `language`                         | auto           | Force language (`uk`, `en`, …)       |
| `response_format`                  | `verbose_json` | `verbose_json` or `text`             |
| `align`                            | `false`        | WhisperX CTC alignment               |
| `diarize`                          | `false`        | Speaker diarization                  |
| `sound_events`                     | `false`        | Sound events (BEATs)                 |
| `aed_min_score`, `aed_smooth_s`, … | server default | Per-request AED tuning               |
| `aed_debug_top_n`                  | `0`            | Top-N AudioSet peaks for diagnostics |

A post-ASR stage runs only when it is enabled on the server (`*_ENABLED=1`) **and** requested
(`=true`). Asking for a stage the server has disabled is not an error; it is skipped.

Errors: `400` for an unknown `language` code or a malformed body, `422` for a missing
`file` or a field of the wrong type, `413` past `MAX_UPLOAD_MB`, `503` with `Retry-After`
when more than `MAX_QUEUED_REQUESTS` requests are already waiting for a slot.

A request takes its place in line when its file starts uploading, so a full line answers
`503` before the file is sent. Send the form fields before `file` (curl `-F` order; the
OpenAI SDK and httpx already do): a `separate=true` that arrives after the file can only be
routed once the whole file is in. A queued request whose client disconnects leaves the line.

The API has no authentication: run it on a trusted network or behind a reverse proxy that
adds one.

```bash
# Transcription only
curl -F "file=@audio.wav" http://localhost:8080/v1/audio/transcriptions

# Everything
curl -F "file=@audio.wav" \
  -F "align=true" -F "diarize=true" -F "sound_events=true" \
  http://localhost:8080/v1/audio/transcriptions
```

### Response

One timeline in `segments`, speech and sounds sorted by time and told apart by `kind`
(abridged):

```json
{
  "task": "transcribe",
  "language": "uk",
  "languages": ["uk", "en"],
  "confidence": 0.91,
  "duration": 312.4,
  "text": "Добрий день. …",
  "segments": [
    {"kind": "speech", "start": 0.52, "end": 3.1, "text": "Добрий день.",
     "confidence": 0.94, "language": "uk", "speaker_id": "spk_0"},
    {"kind": "sound", "start": 3.4, "end": 5.0, "label": "Applause",
     "index": 67, "score": 0.71, "prompt_relevant": true}
  ],
  "speakers": [
    {"id": "spk_0", "speech_seconds": 184.2, "segment_count": 41,
     "embedding": [0.031, -0.12, "…"],
     "embedding_model": "pyannote/speaker-diarization-community-1/embedding"}
  ]
}
```

- `speech` segments: `text`, `confidence`, optionally `language`, `speaker_id`, `words[]`
  (with `align=true`).
- `sound` segments: AudioSet `label`, class `index` among the 447 strong-label classes of the
  model, `score`, and `prompt_relevant` (whether it is worth feeding to a downstream LLM).
- `languages`: every detected language in order of appearance; `language` is the first,
  for OpenAI compatibility.
- `confidence`: duration-weighted mean over speech.
- `dropped_segments` (when > 0): decoded segments the hallucination filter removed
  (text over music or padding with no speech under it; `ASR_HALLUCINATION_FILTER`).
- `speakers` (with `diarize=true`): one row per speaker. Speakers with enough speech get an
  L2-normalized `embedding` and the `embedding_model` that produced it.
- With `align=true`: `alignment_requested`, `alignment_applied`, `alignment_failed`,
  `aligned_at`.

### `POST /v1/audio/transcriptions` with `separate=true`

The same upload becomes a **separation job**: the answer is `202` with `{"id", "status", "url"}` and a `Location` header, and the work runs on the batch lane (`BATCH_CONCURRENT_JOBS`
at a time, `BATCH_QUEUE_MAX` waiting, `503` beyond that). The job separates the recording into
one 48 kHz track per speaker plus the background bed, transcribes every speaker track on its
own (speaker known before decoding, no diarization), embeds each speaker from its track, and
with `sound_events=true` runs BEATs on the background stem. `language` and `align` apply as
for a plain request.

```bash
curl -F "file=@cutscene.mp4" -F separate=true -F align=true \
     http://localhost:8080/v1/audio/transcriptions          # → 202 {"id": "…", "url": "/v1/jobs/…"}
curl http://localhost:8080/v1/jobs/<id>                      # status, stage, progress; result when done
curl -O http://localhost:8080/v1/jobs/<id>/files/speaker_00_48k.wav
curl -X DELETE http://localhost:8080/v1/jobs/<id>            # cancel, or remove a finished job
```

`GET /v1/jobs/{id}` returns `status` (`queued`, `running`, `done`, `failed`, `cancelled`),
`stage` (`separating`, `transcribing i/n`, `embedding`, `sound_events`, `finishing`),
`progress` (0–1), `created_at` / `started_at` / `finished_at` / `expires_at`, the `input`
file name, the `params` it was queued with, `error` for a failed job and, once done,
`result`: the usual transcription body whose speech segments carry `speaker_id`, the
`speakers` roster (with embeddings when `SPEAKERS_ENABLED=1`), `overlaps`, `elapsed_s`, and
`tracks` naming the files `GET /v1/jobs/{id}/files/{name}` serves (`speakers`, `background`,
`speech`, `master`, `rttm`, `metadata`). Files are served only once the job is `done`.
`GET /v1/jobs?limit=50` lists recent jobs (up to 500) without results.

`GET /v1/jobs/{id}` sends an `ETag`. Poll with `If-None-Match: <that etag>` and the answer
is `304` with no body until the job changes, so polling many jobs stays cheap.

- `diarize` and `response_format` are ignored for a job: speakers come from the separation,
  and the result is always JSON.
- Results are deleted `JOBS_RESULT_TTL_H` hours after they finish.
- Jobs are not resumed after a restart: queued and running ones end as `failed` with
  `server restarted before the job finished`. Submit them again.
- `DELETE` on a queued job removes it at once; on a running one it takes effect at the next
  stage boundary (the job ends as `cancelled`); on a finished one it deletes the job and its
  files.
- Errors: `404` from every job endpoint (and for `separate=true`) when `SEPARATE_ENABLED=0`,
  `503` with `Retry-After` when `BATCH_QUEUE_MAX` jobs are already waiting.
- Jobs need `HF_TOKEN` for pyannote (see [Enable speaker diarization](#enable-speaker-diarization)).

Without `separate=true` nothing changes.

### `POST /v1/speakers/embed`

Speaker vectors for time spans the caller already knows — no ASR, no diarization.
Useful to re-embed stored speakers after `SPEAKERS_EMBEDDING_MODEL` changes. Needs
`SPEAKERS_ENABLED=1`.

| Field          | Default | Description                                               |
| -------------- | ------- | --------------------------------------------------------- |
| `file`         | —       | Audio/video file (required)                               |
| `speakers`     | —       | JSON `{"<id>": [[start_s, end_s], ...]}`, ≤ 256 speakers  |
| `min_speech_s` | `3.0`   | Below this much speech a speaker gets `embedding: null`   |
| `max_clip_s`   | `30.0`  | Only the first N seconds of each speaker's spans are used |

```bash
curl -F "file=@interview.mp4" \
  -F 'speakers={"host": [[0.5, 12.0], [40.2, 55.0]], "guest": [[12.3, 39.8]]}' \
  http://localhost:8080/v1/speakers/embed
```

Returns `embedding_model`, `dimension`, and `speakers[]` with `id`, `speech_seconds`,
`embedding`. The clip rule matches the transcription roster, so the vectors are comparable.

### Speaker embedding models

A speaker embedding is a fingerprint of a voice: two clips of the same person give vectors
with high cosine similarity. Vectors from **different models** live in different spaces
(and may differ in length), so never compare or average them. Every vector is tagged with
`embedding_model`, and a client that stores vectors must re-embed or drop them when that id
changes. The default is `pyannote/speaker-diarization-community-1/embedding` (256-d); 1.x
served `pyannote/embedding` (512-d).

Similarity thresholds are model-specific too. Community-1 scores the same voice higher than
the 1.x model, so a 1.x threshold maps up to keep the same false-accept rate: 0.70 → 0.80,
0.75 → 0.84, 0.82 → 0.90 (calibrated on 778 labeled speakers).

## How it works

```
upload (1 file) → MediaWorkspace → VAD → Whisper (parallel chunks)
                → [align] → [diarize ∥ sound_events] → JSON
```

1. **Decode once.** The upload is converted into a temporary `MediaWorkspace`: one 16 kHz mono
   WAV that every later stage, sound events included, reads windows from instead of
   re-decoding. A WAV, FLAC, MP3 or Ogg file that is a single audio stream is decoded in the
   process with the FFmpeg libraries; video, MP4 / M4A, several streams, or anything those
   fail on goes through the `ffmpeg` program. The directory is deleted when the request finishes.
1. **Find speech.** Silero VAD streams through the 16 kHz WAV in blocks (`VAD_STREAM_BLOCK_S`)
   without loading the whole file, and cuts speech into chunks of at most `VAD_MAX_CHUNK_S`.
1. **Transcribe.** Whisper transcribes the chunks in parallel (`ASR_PARALLEL_WORKERS`),
   detecting the language per chunk, so mixed-language recordings come out right. Windows of
   requests that are waiting at the same moment share one decode call (`ASR_BATCH_WINDOWS`).
1. **Post-ASR stages**, as requested:
   - **Alignment** refines word timestamps with a WhisperX CTC model for the language. Each
     segment keeps its text and gets the words of all its sentences; its start and end become
     those of its first and last word. The words are placed over the whole stretch Whisper
     gave the segment (cut at the end of the audio), so a pause inside a line does not pull
     the words after it forward. A CTC model marks where a character is emitted, not where
     its sound starts and stops, so next to a pause the edges of a word are then moved out
     to where its sound does (the level 30 dB below the word's loudest 10 ms, and above the
     background): a clip cut at a segment's start and end holds the whole first and last
     word. An edge never passes the neighbouring word, and it stays where the model put it
     when the sound runs on for longer than 0.5 s after a word (0.3 s before it) with no
     recognised word there: that is speech the recogniser left out, a laugh or music, not
     the word.
   - **Diarization** runs pyannote on in-memory windows of the 16 kHz WAV. Files longer than
     `SPEAKERS_CHUNK_S` (default 600 s) are diarized in overlapping chunks in parallel
     (`SPEAKERS_PARALLEL_WORKERS`). Speakers are
     then linked across chunks by voice: first within the overlap, then against every
     speaker seen so far, and a final pass merges duplicate ids whose voices match
     (`SPEAKERS_LINK_THRESHOLD`). `SPEAKERS_CHUNK_S=0` diarizes the file in one pass.
   - **Sound events** run BEATs fine-tuned on AudioSet strong labels (447 classes, 40 ms
     frames) over 10 s windows, `SOUND_EVENTS_BATCH_WINDOWS` at a time; a short take is
     padded to 10 s. Framewise probabilities are smoothed over `SOUND_EVENTS_SMOOTH_S` and
     thresholded into events. Diarization and sound events run side by side.

Whisper, VAD (one copy per concurrent request, a few MB each), and the alignment models for
`WORD_ALIGN_PRELOAD` languages load at startup.
BEATs, pyannote, and alignment models for other languages load on the first request that
needs them, which keeps startup VRAM low on shared GPUs.

### Separation jobs

```text
separate=true → JOBS_DIR/<id>/ → batch lane (BATCH_CONCURRENT_JOBS)
              → separation → Whisper per speaker track → embeddings → [sound_events] → result.json
```

1. **Separate.** The pipeline from [docs/separate/USAGE.md](docs/separate/USAGE.md) runs on the
   upload: BS-RoFormer splits speech from the bed (the background keeps the original mix
   wherever nobody speaks and takes the instrumental stem only under speech), Nemotron-3
   diarizes the vocals stem, every speaker gets a voice profile from the stretches of the
   file where they talk alone, MossFormer2 splits overlapped speech and the profiles decide
   which voice goes to which track, and each speaker gets a full-length 48 kHz track. No
   voice samples and no cast list are needed. With `SEPARATE_EMBEDDINGS=wespeaker` the job
   borrows the service's embedding model, so RoFormer, Nemotron-3 and MossFormer2 are the
   extra models; they form the `separation` model group.
1. **Transcribe each track** with the same Whisper as interactive requests. The speaker is
   known before decoding, and with the music gone the hallucination filter has less to do.
   Where the speech is on a track is known too: it is the speaker's diarized turns, the rest
   is silence. So the speech detector (Silero) is not asked for a track, and Whisper is shown
   every turn, a shout or a two-word reply the detector would pass over included. A word
   Whisper times inside the silence is put back into the turn it belongs to before the
   hallucination filter looks at the segment.
1. **Embed** each speaker from their own track, in the same space as `/v1/speakers/embed`.
1. **Sound events** (with `sound_events=true`) run BEATs on the background track.

Every GPU stage of a job takes a GPU token at batch priority, so interactive requests get the
card first at each stage boundary. A job's stage cache lives in `JOBS_DIR/cache`.

### Many clients at once

The GPU sets the throughput: `MAX_CONCURRENT_REQUESTS` files at a time. Everything else is
built so that many more clients can be connected, waiting or polling without slowing those
down:

- **Waiting is cheap.** A queued request waits on the event loop and holds no server thread.
  Only running requests take a thread. `/health`, job polls and downloads stay responsive
  with a full line.
- **Rejection is early.** A request takes its place in line when its file starts uploading.
  With the line full, the client gets `503` before sending the file. Uploads go to
  `UPLOAD_DIR` in one write, and `MAX_UPLOAD_MB` caps them.
- **Polling is cheap.** Job routes run in worker threads and never block the event loop.
  SQLite runs in WAL mode with a separate read connection. `GET /v1/jobs/{id}` answers
  `304` to `If-None-Match`. Expired jobs are swept by a background thread every minute.
- **One process per GPU.** Do not run several uvicorn workers: each would load its own copy
  of every model. To serve more, run more instances (one per GPU or host) behind a load
  balancer, and route by the `requests` and `batch` figures in `/health`.

For untrusted or slow networks, put a reverse proxy in front. It holds slow clients so they
cannot tie up the service's connections. A starting point for nginx:

```nginx
client_max_body_size 4g;          # match MAX_UPLOAD_MB
proxy_request_buffering on;       # nginx takes the whole upload before the service sees it
proxy_read_timeout 3600s;         # long files take a while to transcribe
```

With `proxy_request_buffering on`, nginx takes the whole file before the service sees the
request, so the early `503` comes after the upload. Turn it off if early rejection matters
more than protection from slow clients.

## Troubleshooting

| Symptom                                                                                          | Cause and fix                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `/health` does not answer for minutes after the first start                                      | Whisper is downloading (about 3 GB for `large-v3`). Follow `docker logs -f audio-intel`; the cache volume makes later starts fast.                                                   |
| `whisper.device is 'cuda' but no CUDA GPU is available`                                          | The container has no GPU: add `--gpus all` and install the NVIDIA Container Toolkit, or switch to [CPU-only](#cpu-only). Locally, `torch` may be a CPU build (see `TORCH_INDEX`).    |
| No `speaker_id` / `speakers` in the response                                                     | Needs both `SPEAKERS_ENABLED=1` on the server and `diarize=true` in the request. If both are set, look for `Speaker diarization` errors in the logs (next row).                      |
| Log: `Speaker diarization models failed to load` with `GatedRepoError 403` or `accept its terms` | The account behind `HF_TOKEN` has not accepted the model's conditions. Accept them on the model page; the next `diarize=true` request loads the models, no restart needed.           |
| `Could not load libtorchcodec` (local install)                                                   | pyannote 4 decodes audio through torchcodec, which needs FFmpeg 4–7 shared libraries. Install your distribution's ffmpeg libraries, or use the Docker image, which has them.         |
| `CUDA out of memory`                                                                             | Too many model copies: lower `ASR_PARALLEL_WORKERS`, `MAX_CONCURRENT_REQUESTS`, `SPEAKERS_*_WORKERS`, or use `ASR_MODEL=large-v3-turbo`.                                             |
| The first `diarize` / `sound_events` request is slower than the rest                             | Expected: those models load on first use.                                                                                                                                            |
| `bind: address already in use`                                                                   | Port 8080 is taken: map another one (`-p 9090:8080`, or `AUDIO_INTEL_PORT` in `.env`).                                                                                               |
| `separate=true` or `/v1/jobs` answers `404` `SEPARATE_ENABLED=0: no job lane`                    | The job lane is off: set `SEPARATE_ENABLED=1` and restart.                                                                                                                           |
| Job `failed` with `Failed to load pyannote/speaker-diarization-community-1`                      | Separation takes its voice profiles (and, with `diarization.backend: pyannote_community1`, its diarization) from the gated pyannote model: set `HF_TOKEN` and accept its conditions. |
| Job `failed` with `Failed to load nvidia/Nemotron-3-Diarization`                                 | Local install with `transformers` older than 5.18: `pip install "transformers>=5.18,<6"` (the image has it), or set `diarization.backend: pyannote_community1` in `SEPARATE_CONFIG`. |
| Log: `mossformer2 TSE unavailable … falling back to adaptive Wiener`                             | Local install without ClearerVoice: `pip install --no-deps clearvoice==0.1.2` (the image has it). Until then overlapped speech is only attenuated, not separated.                    |
| Job `failed` with `server restarted before the job finished`                                     | Jobs are not resumed after a restart; submit the file again.                                                                                                                         |
| Job result has `speakers` without `embedding`                                                    | `SPEAKERS_ENABLED=0`: the roster embeddings come from the service's speaker model. Enable it (with `HF_TOKEN`).                                                                      |
| The first separation job is slow to start                                                        | BS-RoFormer (640 MB), MossFormer2 (670 MB) and Nemotron-3 (400 MB) download and load on first use (the `separation` model group).                                                    |

## Project layout

```
src/                         # import: audio_intel.*
├── audio/                   # MediaWorkspace, decode, chunking
├── common/                  # ModelPool, GPU tokens, model-group residency
├── vad/                     # Silero VAD, VadPipeline
├── transcribe/              # WhisperEngine, HTTP Transcriber
├── align/                   # WhisperX CTCAligner
├── quality/                 # text normalization
├── diarization/             # pyannote + speaker merge/embeddings
├── events/                  # BEATs sound events (model code vendored in beats/)
├── jobs/                    # job store (SQLite), batch lane, separation job
├── separate/                # speaker separation pipeline (runs as a job)
└── server/                  # FastAPI app
docs/separate/               # separation: usage, model selection, development
scripts/                     # setup / run / uninstall, smoke checks, eval scripts
```

## pip extras

```bash
pip install -e .              # core: faster-whisper, decode
pip install -e ".[server]"    # + FastAPI, pyannote, torchaudio (BEATs)
pip install -e ".[vad]"       # + silero-vad
pip install -e ".[separate]"  # + audio-separator (BS-RoFormer), transformers (Nemotron-3), SpeechBrain
pip install -e ".[all]"       # server + vad + separate
pip install -e ".[dev]"       # pytest, ruff, pre-commit, separate-core (stub backends)
# WhisperX pins pyannote.audio < 4 but its alignment never imports it, and ClearerVoice
# (MossFormer2 for overlapped speech) pins numpy < 2 and old exact versions its MossFormer2
# code does not need, so both are installed without deps (scripts/setup.* and the Dockerfile
# do this for you):
pip install --no-deps whisperx==3.7.9 clearvoice==0.1.2
pip install nltk pandas "transformers>=5.18,<6"
```

`pyproject.toml` is the only dependency list; the Dockerfile installs from it too.

## Development

Recommended editor setup: [`.vscode/extensions.json`](.vscode/extensions.json) and [`.vscode/settings.json`](.vscode/settings.json) (Python, Ruff, pytest).

```bash
./scripts/setup.sh          # or .\scripts\setup.ps1 — installs dev tools and the git hook
python -m pytest tests/
```

Before each commit, these run automatically:

- **ruff** — lint (`--fix`) and format for `*.py`
- **mdformat** — format `*.md`

Run manually on all files:

```bash
pre-commit run --all-files
```

Unit tests need no GPU and download no models (chunking, normalization, alignment bridge,
AED and speaker helpers, the job store, batch lane and job API, and the separation pipeline on
its stub backends in `tests/separate/`). The separation package has its own
[development notes](docs/separate/DEVELOPMENT.md).

`scripts/image-smoke.sh <image>` checks a built image on a CPU-only machine: decodes audio
through torchcodec/FFmpeg, imports the native stack (torch, pyannote, WhisperX alignment,
CTranslate2), and runs the tests against the image's own dependencies. CI runs it whenever
the image recipe changes.

`scripts/gpu-smoke.sh <image> <sample media> [model] [diarize] [align]` is the GPU half, run
on the host that will serve: it asserts torch ships kernels for the card (a Blackwell card
needs the CUDA 12.8 image), that CTranslate2 sees the GPU, then starts the service and
transcribes the sample. `HF_TOKEN` in the environment enables `diarize=1`.

`scripts/eval_hallucination.py <manifest.jsonl>` measures the hallucination filter on a
labelled corpus (speech clips with reference text, non-speech audio such as separated
background stems) and prints a threshold grid; its docstring has the manifest format and
the `docker run` line. Change the filter's defaults only with its numbers.

`scripts/eval_separate_embeddings.py <recording>... --out ./eval_sep` runs separation with
both embedding backends (`speechbrain_ecapa`, `wespeaker`) and reports where the diarization,
overlap decisions and speaker tracks differ. It is how `SEPARATE_EMBEDDINGS=wespeaker` was
chosen; rerun it before changing that default.

## Releases

Images are published to `ghcr.io/thesydoruk/audio-intel` by
[`release.yml`](.github/workflows/release.yml):

1. Bump `version` in `pyproject.toml` and merge to `main`.
1. Push a matching tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.
1. The workflow builds the image, runs the smoke check, pushes `:<version>` and `:latest`,
   then creates the GitHub Release. A tag that does not match `pyproject.toml` fails fast,
   and nothing is published unless the smoke check passes.

## Contributing

See [CONTRIBUTING.md](.github/CONTRIBUTING.md) for setup, tests, and pull-request
expectations. This project follows the [Contributor Covenant](.github/CODE_OF_CONDUCT.md).
Security reports go through [SECURITY.md](.github/SECURITY.md), not public issues.

## License

Copyright (c) 2026 [Valerii Sydoruk](https://github.com/thesydoruk).
This project's source code is released under the [MIT License](LICENSE).

Third-party libraries and pretrained models keep their own licenses and terms.
In particular, pyannote checkpoints on Hugging Face
(`pyannote/speaker-diarization-community-1`, CC-BY-4.0) are gated:
accept their conditions and set `HF_TOKEN` before enabling diarization.
The sound-event model is BEATs (Microsoft, MIT) fine-tuned on AudioSet strong labels
(Google, CC BY 4.0) by [PretrainedSED](https://github.com/fschmid56/PretrainedSED) (MIT). Its
inference code is vendored in `src/events/beats/` with those notices; its checkpoint
`BEATs_strong_1.pt` is downloaded from the PretrainedSED release on first use, and that
release states no licence of its own for the checkpoint.
Whisper, Silero VAD, WhisperX align models, the sound-event checkpoint, and the separation
models (BS-RoFormer through audio-separator, NVIDIA Nemotron-3 diarization, ClearerVoice
MossFormer2, SpeechBrain SepFormer / ECAPA) are downloaded
separately and are not redistributed in this repository; see
[docs/separate/MODEL_SELECTION.md](docs/separate/MODEL_SELECTION.md#licenses).
