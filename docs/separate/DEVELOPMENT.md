# Speaker separation: development

The separation pipeline lives in `src/separate/` (package `audio_intel.separate`). It was the
standalone split-speakers project and keeps its shape; the service's `scripts/setup.sh` sets up
the environment, and `pip install -e ".[separate]"` adds the model backends.

## Layout

```text
src/separate/
  default.yaml            all defaults, documented inline (ships inside the package)
  audio/                  decode / master WAV / streaming resample / chunking / timeline math,
                          bed.py: the gated background bed (master outside speech, instrumental under it)
  cache/                  content-addressed stage cache (JSON, npy, stem files)
  embeddings/             speaker profile bank (centroids, enrollment clips)
  evaluation/             synthetic scenarios A–J
  models/
    base.py               interfaces: SourceSeparator, Diarizer, SpeakerEmbedder, OverlapDetector,
                          TargetSpeakerExtractor, SpeechEnhancer, SpeechSuperResolution
    registry.py           config -> backend
    separation/           BS-RoFormer (audio-separator) + gated bed, identity
    diarization/          Nemotron-3 (transformers), pyannote, stub
    embeddings/           SpeechBrain ECAPA, WeSpeaker (pyannote community-1), stub
    overlap/              co-activity / pyannote OSD, stub
    tse/                  blind.py: blind separation + choice of the source by voice profile;
                          MossFormer2 and SepFormer on top of it; adaptive Wiener, WeSep adapter, stub
    enhancement/          ClearerVoice, identity
    super_resolution/     ClearerVoice SR, soxr
  pipeline/orchestrator.py  the stages, in order
  pipeline/speakers.py      solo frames, voice profiles from them, label cleanup
  pipeline/metadata.py      metadata.json + RTTM
  report/                 HTML report
  stitching/              crossfaded assembly of full-length tracks
  tracking/               cross-chunk identity assignment (chunked mode only)
tests/separate/           offline tests on the stub backends
```

## Pipeline stages (orchestrator.py)

1. `materialize_master_wav` — decode once to `_master_48k.wav` (mono/stereo per `audio.master_channels`).
1. `_separate` — BS-RoFormer → `_speech_48k.wav` (vocals stem) + `background_48k.wav` (the gated bed:
   master where the vocals stem is quiet, instrumental under speech); cached by master hash + model + gate.
1. `_diarize_full` (or `_diarize_chunked`) on the 16 kHz speech stem → global turns; in full mode
   `_clean_labels` merges the labels that are not speakers of their own; then `merge_segments`,
   `relabel_by_duration` (speaker_00 = talks most).
1. Overlap detection on the turns.
1. `_build_profiles` — a voice profile per speaker from the frames where they talk alone
   (`embeddings.profile_source: solo_frames`; `turns` = whole clean turns) + an enrollment clip.
   The profile bank is made anew for every `run()`: one pipeline object serves many files, and
   `speaker_00` of one file is not `speaker_00` of the next.
1. `_extract` — each turn is split by `split_by_overlap` into single / overlapped parts, padded by
   `stitching.segment_pad_ms`, and written with `TrackStitcher` (raised-cosine crossfades; padded
   neighbours overlap so there is no dip at the seam). An overlapped part goes through the TSE
   backend with the speaker's profile and the profile of the other speaker of that region.
1. `_finish` — export tracks, residual background if configured, RTTM, metadata, report.

## Sharing models with the service

`registry.py` reads an optional `_providers` entry in the config: `_providers.diarization` and
`_providers.embedding` are callables that return an already loaded pyannote `Pipeline` /
`Inference`. The transcription service passes its own instances there, so one copy of each model
serves both transcription and separation in one process. Without providers (the tests, the eval
scripts) the backends load their own copies. The service passes `diarization` when `SPEAKERS_ENABLED=1`, and
`embedding` only when `SEPARATE_EMBEDDINGS=wespeaker` as well (the default). The `diarization`
provider is used only by `diarization.backend: pyannote_community1`; with any other backend
`SeparationEngine` drops it, so a job does not hold the service's diarization model group.

`_providers.gpu_guard` is a context-manager factory the orchestrator wraps around every GPU stage;
the service passes one that takes a GPU token at batch priority, so interactive requests go first.
Without one the orchestrator uses `nullcontext`.

The service side lives in `src/jobs/`:

```text
src/jobs/
  store.py          SQLite rows (WAL, separate read connection) + one directory per job under JOBS_DIR;
                    orphans fail on start
  lane.py           bounded worker pool (BATCH_CONCURRENT_JOBS, BATCH_QUEUE_MAX)
  separate_job.py   SeparationEngine (config overrides, the `separation` model group) and the job stages:
                    separating → transcribing → embedding → sound_events → finishing
  service.py        what the HTTP layer calls (from worker threads): submit, render (poll body + ETag),
                    files, cancel/delete; a janitor thread purges expired jobs every minute
```

`SeparationEngine.build_config` overrides `default.yaml` (plus `SEPARATE_CONFIG`) for the service:
the embedding backend, `cache.dir = JOBS_DIR/cache`, the device, no HTML report, resume on, and
`device.unload_idle_models: false` (the model group handles unloading).

## Tests

```bash
python -m pytest tests/separate      # offline, stub backends; no torch needed
python -m pytest tests/test_separate_job.py tests/test_job_store.py tests/test_batch_lane.py tests/test_jobs_api.py
ruff check src tests scripts
```

`tests/separate/` covers chunking, tracking, stitching continuity, overlap splitting, cache/IO,
device resolution, the gated bed, the RoFormer adapter against a fake `audio_separator`, the
separation registry, and end-to-end runs in full and chunked mode (mono and stereo, residual
background reconstruction). The job tests cover the store, the lane, the job stages against a fake
transcriber, and the `/v1/jobs` API (skipped without `httpx`). They run in the service's CI with
the `dev` extra, which pulls `separate-core` (scipy, soxr, pyyaml, tqdm) but no model backends.

`scripts/eval_separate_embeddings.py` compares the embedding backends on real recordings (needs the
`separate` extra and a GPU); see [MODEL_SELECTION.md](MODEL_SELECTION.md).

## Coding guidelines

- Never write to the source file; everything derives from `_master_48k.wav`.
- Time is always seconds on the master timeline; convert to samples only at the edges.
- Diarization labels are only trusted after `relabel_by_duration` (full mode) or the tracker (chunked).
- Heavy models live behind the interfaces in `models/` and are built by `registry.py`; adapters log a
  warning and fall back when an optional dependency is missing, never silently.
- Keep every output the same length as the master. `TrackStitcher` guarantees this for speaker tracks;
  separators must return stems the same length as their input.

## Optional dependencies

| Extra           | Provides                                                                                                                                                                                                                 |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `separate-core` | scipy, soxr, pyyaml, tqdm — the pipeline with stub backends, and the tests                                                                                                                                               |
| `separate`      | `separate-core` + `audio-separator` (BS-RoFormer) + `transformers` (Nemotron-3) + `speechbrain` (ECAPA, SepFormer) + what ClearerVoice's MossFormer2 imports (`yamlargparse`, `torchinfo`); pyannote comes with `server` |
| `all`           | server, vad, separate                                                                                                                                                                                                    |

ClearerVoice itself (MossFormer2 for overlapped speech; optional enhancement and
super-resolution) is not an extra: see [ClearerVoice in the image](#clearervoice-in-the-image).

## Windows notes

- SpeechBrain normally symlinks model files from the Hugging Face cache, which needs Developer Mode on
  Windows. The adapters switch to copying automatically on Windows (`SPEAKER_EXTRACT_SB_COPY=1` forces
  it elsewhere).

## Hugging Face access

pyannote models are gated: accept the terms on the model card, then set `HF_TOKEN` in the
environment (the service reads `.env`). The `wespeaker`
backend loads from the same gated community-1 repository. Nemotron-3 and MossFormer2 are not
gated.

## ClearerVoice in the image

`clearvoice` 0.1.2 pins `numpy < 2` and exact old versions of `librosa`, `soundfile` and
`rotary-embedding-torch` (0.8.3, outside the `< 0.7` range of audio-separator), so it cannot
be installed next to the rest with its dependencies. Its MossFormer2 code needs none of those
versions: every weight of `MossFormer2_SS_16K` loads with the image's packages. The Dockerfile
and `scripts/setup.*` install it with `--no-deps`; `yamlargparse` and `torchinfo`, which it
imports, come with the `separate` extra.

`MossFormer2TSE` takes only the network from the package
(`clearvoice.networks.CLS_MossFormer2_SS_16K`) and calls it on a whole window. The package's
own file-based wrapper is not used: it decodes anything longer than two seconds in independent
windows without matching the order of the sources between them, so a voice can jump from one
output to the other mid-region. Two more things the adapter guards against: the package picks
the GPU with the most free memory and makes it the process-wide current device (the adapter
puts the previous one back and moves the network to the pipeline's device), and when its
checkpoint is missing it goes on with untrained weights after a printed warning (the adapter
checks the checkpoint first; it comes from `alibabasglab/MossFormer2_SS_16K` into the Hugging
Face cache, or from `tse.mossformer2_checkpoint_dir`).

## transformers

Nemotron-3 needs `transformers` 5.18 or newer, which in turn needs `huggingface-hub` 1.31 or
newer. WhisperX 3.7.9 declares `huggingface-hub < 1.0`, one more reason it is installed with
`--no-deps`; its alignment code runs unchanged on the newer pair. `scripts/image-smoke.sh`
checks in the built image that transformers knows the model and that the MossFormer2 network
imports.

## audio-separator in the image

`audio-separator` declares the dependencies of every architecture it can run (Demucs, `diffq`,
`onnx2torch` with torchvision, onnx). The RoFormer path imports none of them, and `diffq` has
no wheel for the image's Python and needs a compiler the runtime image lacks, so the Dockerfile
installs `audio-separator --no-deps` and then the packages the RoFormer path does import
(`beartype`, `rotary-embedding-torch`, `onnxruntime`, `pydub`, `ml_collections`, `resampy`,
`audioread`; `librosa`, `einops`, `soundfile`, `tqdm`, `pyyaml`, `requests` come with the other
extras). When bumping `audio-separator`, import `audio_separator.separator` in the built image
and run one job; a missing module shows up there, not in the unit tests.

`RoformerSeparator` writes the input as a float32 WAV at half scale and reads the stems back
at double: audio-separator mirrors the input subtype for its outputs (float in, float out) and
rescales any stem whose peak exceeds `normalization_threshold` (1.0 at most), which would break
`Instrumental == source − Vocals`; at half scale no stem gets there. It also fixes the sample
rate per `Separator` instance, so the adapter rebuilds it when an input arrives at another
rate (the model runs at the input rate; 48 kHz measured at least as clean as a 44.1 kHz round
trip).
