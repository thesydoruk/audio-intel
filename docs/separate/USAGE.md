# Speaker separation: usage

A separation job splits one recording into sample-aligned 48 kHz tracks: one clean mono
track per speaker (silence where they are not talking), one background track with everything
that is not speech (music, effects, ambience), and `diarization.rttm` + `metadata.json` with
who speaks when on the same timeline. Every file has exactly the length of the master, so the
tracks drop into a DAW or a dubbing pipeline as they are: run ASR per speaker track, replace it
with the dub, keep the background bed.

Nothing but the recording is needed: no voice samples and no cast list. The speakers, their
voice profiles and the split of overlapped speech all come from the file itself.

Separation runs inside the service as a background job: send the file to
`POST /v1/audio/transcriptions` with `separate=true`, and the job separates the recording,
then runs Whisper on every speaker track (see
[the README](../../README.md#post-v1audiotranscriptions-with-separatetrue) for the job API).
Whisper is shown the speaker's diarized turns, not what a speech detector finds on the track:
a track is silence outside the turns, and the detector passes over some voices (a child's
shout, a two-word reply) that the diarizer did give a turn.
There is no standalone command-line entry point.

## Quick start

```bash
# the service, with the job lane on (SEPARATE_ENABLED=1 is the default) and HF_TOKEN for the
# gated pyannote repository the voice-profile model comes from
docker run --rm --gpus all -p 8080:8080 -e HF_TOKEN=hf_xxx \
  -v audio-intel-models:/var/lib/whisper -v audio-intel-jobs:/var/lib/jobs \
  ghcr.io/thesydoruk/audio-intel:3.2.1

curl -F "file=@recording.mp4" -F separate=true http://localhost:8080/v1/audio/transcriptions
#   → 202 {"id": "<id>", "status": "queued", "url": "/v1/jobs/<id>"}
curl http://localhost:8080/v1/jobs/<id>                       # status, stage, progress, result
curl -O http://localhost:8080/v1/jobs/<id>/files/speaker_00_48k.wav
curl -O http://localhost:8080/v1/jobs/<id>/files/background_48k.wav
```

Result: `speaker_00_48k.wav …`, `background_48k.wav`, `_speech_48k.wav`, `diarization.rttm`,
`metadata.json` under `JOBS_DIR/<id>/out/`, served by `GET /v1/jobs/<id>/files/<name>`. All
WAVs have identical length.

The models volume keeps the downloads (BS-RoFormer, Nemotron-3, MossFormer2, pyannote) between
runs (`HF_HOME`, `TORCH_HOME` and `AUDIO_SEPARATOR_MODEL_DIR` all point into `/var/lib/whisper`).

For local development, `pip install -e ".[separate]"` adds the model backends on top of the
service dependencies (see [DEVELOPMENT.md](DEVELOPMENT.md#optional-dependencies)).

## How it works

```text
input (any audio/video ffmpeg can read)
        |
        v
48 kHz master WAV (mono or stereo; the source is never touched)
        |
        v
BS-RoFormer (audio-separator)  ──► Vocals stem ──► gate ──►  background_48k.wav
        |  Vocals stem                                      (master where nobody speaks,
        v                                                    Instrumental stem under speech)
Nemotron-3 diarization (whole file: who talks in every 10 ms frame, overlaps included)
        |
        +──► label cleanup: a label with under 2 s of speech, or two labels with one voice,
        |    are merged
        +──► overlap regions (>= 2 speakers active at once)
        +──► voice profile per speaker, from the frames where they talk alone
        |
        v
per-speaker assembly
   single-speaker turns  → speech stem, cut & crossfaded         (48 kHz native)
   overlapped turns      → MossFormer2 blind separation at 16 kHz,
                           the two sources given to the two speakers by their profiles,
                           16 → 48 kHz
        |
        v
speaker_00_48k.wav, speaker_01_48k.wav, …  +  metadata.json, diarization.rttm
```

Diarizing the *vocals stem* instead of the raw mix makes the diarizer far more robust to music,
and BS-RoFormer is the strongest open vocals separator available. Blind fixed-N separation is
used only inside short overlap regions, where it is the right tool; who is who over the whole
file comes from the diarizer and the voice profiles.

### Speakers and their voice profiles

The pipeline has to know each speaker's voice to decide which of the two separated sources of
an overlap is theirs. It learns the voices from the recording itself
(`audio_intel.separate.pipeline.speakers`):

- **Labels.** The diarizer labels every frame. Labels that are not speakers of their own are
  merged first (`diarization.cleanup`): a label with less than `min_label_seconds` (2 s) of
  speech in all joins the label whose voice is nearest, then two labels whose profiles are at
  least `merge_similarity` (0.6) alike become one. A take where no label reaches
  `min_label_seconds` (a bark, a one-word reply) has no profile to compare, and the diarizer
  now and then gives such a line to two labels at once. There the overlap separator is asked
  instead: when the take has exactly two labels, they share at least `one_voice_min_overlap`
  (0.2 s) and `one_voice_min_part` (a third) of the shorter one, and the weaker of the
  separator's two sources holds less than `one_voice_share` (2 %) of the energy of the shared
  frames, one voice is talking and the shorter label joins the longer. Two labels that only
  follow each other are left alone: the separator puts consecutive voices into one source and
  cannot tell them apart. `metadata.json` lists what was merged under `extra.label_merges`
  (`reason`: `short`, the similarity of the two profiles, or `one_voice`), by the diarizer's
  own label names (the tracks are numbered by speech time afterwards).
- **Profiles.** A speaker's profile is the mean embedding of the audio where they talk
  **alone**: every frame the diarizer gives to them and to nobody else within
  `embeddings.solo.margin` (0.25 s), joined and embedded in 3 s pieces. A whole turn is not
  used as it is, because a turn that touches an overlap holds two voices and a profile
  averaged from it is close to both separated sources. A speaker who is never alone gets a
  profile from their longest turn; it is marked as not clean (`extra.profiles` in
  `metadata.json` says where each profile came from) and the other speaker's profile decides.
- Profiles belong to one recording. Nothing is carried over to the next job.

Limits worth knowing: Nemotron-3 follows at most **8 speakers** in a file; two speakers with
very similar voices can end up under one label (and so on one track); a voice that changes a
lot within the file (shouting, a filter, heavy music under it) can be split in two.

### The background bed

A separation model's instrumental stem is a lossy re-synthesis of the mix. Played where
nobody speaks, it is pure artefact: there was no voice to remove. So the background is not the
model's `Instrumental` as such but a **gated bed** built from both stems
(`audio_intel.separate.audio.bed.gate_bed`):

- the vocals stem is scanned in 20 ms frames; frames within `bed.threshold_db` (default
  -45 dB) of the stem's loudest frame count as speech;
- every speech region is held for `bed.hold_ms` (150 ms) on both sides;
- inside a region the bed is the `Instrumental` stem, sample for sample; outside it, further
  than `bed.fade_ms` (150 ms) from any region, the bed is the **original master, bit for bit**;
  the ramps between are linear.

The vocals stem is the right gate because it marks where the *original* voice is at sample
precision, which is exactly where the bed must not contain it; where the dub lands later is
irrelevant to the bed. With BS-RoFormer the `Instrumental` stem is exactly `master − Vocals`,
so inside a region the bed is the master with the voice subtracted, and nothing else changes.

## Configuration

A job reads `SEPARATE_*` from the service environment (`SEPARATE_ENABLED`, `SEPARATE_DEVICE`,
`SEPARATE_EMBEDDINGS`, `SEPARATE_CONFIG`) and everything else from
[`src/separate/default.yaml`](../../src/separate/default.yaml), which documents every key
inline. `SEPARATE_CONFIG` points at a partial YAML: list only the keys to change, the rest keep
their defaults. For example:

```yaml
separation:
  bed:
    threshold_db: -50       # catch quieter voice tails (more of the bed comes from the model)
diarization:
  num_speakers: 2           # when the cast is known
stitching:
  segment_pad_ms: 200
```

Keys worth knowing:

| Key                                        | Meaning                                                                                                                       |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| `audio.master_channels`                    | `keep` (default, at most 2) / `mono` / `stereo`: layout of the master and so of `background_48k.wav`                          |
| `separation.backend`                       | `roformer` (default; the only model) / `residual` (background = master − Σ speaker tracks) / `none` (no background)           |
| `separation.model`                         | audio-separator checkpoint name; default `model_bs_roformer_ep_317_sdr_12.9755.ckpt`                                          |
| `separation.overlap`, `batch_size`         | RoFormer inference windows (`null` = model defaults, 4 and 1)                                                                 |
| `separation.bed.*`                         | the gate above: `threshold_db`, `hold_ms`, `fade_ms`                                                                          |
| `separation.write_speech_stem`             | keep `_speech_48k.wav` (the vocals stem) among the outputs                                                                    |
| `diarization.backend`                      | `nemotron3` (default) / `pyannote_community1` (the previous default; borrows the service's loaded pipeline)                   |
| `diarization.cleanup.*`                    | merging of labels that are not speakers of their own: `enabled`, `min_label_seconds`, `merge_similarity`, `one_voice_*`       |
| `diarization.num_speakers` / `min` / `max` | constrain pyannote when the cast is known; Nemotron-3 takes no such hints and ignores them                                    |
| `diarization.mode`                         | `full` = one pass over the whole file (default); `chunked` = 45 s chunks + identity re-linking                                |
| `embeddings.profile_source`                | `solo_frames` (default: profiles from the frames where a speaker talks alone) / `turns` (whole clean turns)                   |
| `tse.backend`                              | `mossformer2` (default) / `sepformer` / `adaptive_wiener` / `wesep` / `stub`; `pipeline.run_tse: false` leaves overlaps mixed |
| `tse.joint`                                | give the two sources of an overlap to its two speakers together (default) instead of each picking alone                       |
| `enhancement.enabled`                      | ClearerVoice enhancement; off by default                                                                                      |
| `stitching.segment_pad_ms`                 | padding around every diarized turn before it is cut                                                                           |
| `pipeline.run_*`, `pipeline.force`         | skip stages / ignore the stage cache                                                                                          |

Anything other than `roformer`, `residual` or `none` as `separation.backend` (a leftover
`demucs`, say) fails the job at once: there is one separator, no fallback.

### Overlap handling

Where two or more people talk at once, the speech stem is split into two sources with
ClearerVoice MossFormer2 (`MossFormer2_SS_16K`, 16 kHz), in windows of 8 s. Each source is
embedded and the two are given to the two speakers of the region **together**: the assignment
with the larger summed similarity to their profiles wins (`tse.joint`). Picked separately,
both speakers tend to take the same source (the louder voice), which then sounds on both
tracks while the other voice is lost.

A separator returns its sources at a level of its own (MossFormer2 some 35 dB over its input,
SepFormer each source at a scale and polarity of its own), so every source is first fitted
back to the region it came from: the gains that make the sources add up to the mixture. A
voice then has in an overlap the level it has in the recording, not the level of a peak limit.

That audio is band-limited to 8 kHz (soxr upsampling by default; ClearerVoice super-resolution
with `super_resolution.backend: clearvoice_mossformer2_sr_48k`). Overlaps are usually a small
fraction of a conversation, so the rest of each track stays native 48 kHz.

MossFormer2 separates two voices. Where three people talk at once, each speaker's source is
still chosen against the one who talks most in that region, and the third voice stays in one
of the two sources.

`sepformer` is the previous separator (SpeechBrain `sepformer-whamr16k`), kept for comparison;
`adaptive_wiener` is a dependency-free fallback that only attenuates the other speaker, and
what `mossformer2` falls back to, with a warning, when ClearerVoice is not installed;
`pipeline.run_tse: false` leaves the overlap as-is on both tracks.

### Speaker embeddings

`embeddings.backend` in the config picks the voice model behind speaker profiles and overlap
source matching: `speechbrain_ecapa` (192-d; what the thresholds in `default.yaml` were tuned
for) or `wespeaker` (pyannote community-1, 256-d: the space the transcription service's speaker
roster uses, so a track's profile compares directly with the voices the service has stored).

The service sets `wespeaker` through `SEPARATE_EMBEDDINGS` (its default): it already holds that
model for its roster and lends it to the pipeline, so a job loads nothing extra. The numbers
in [MODEL_SELECTION.md](MODEL_SELECTION.md) for overlapped speech were measured with
`wespeaker`.

## Outputs

```text
JOBS_DIR/<id>/out/
  _master_48k.wav         decoded master (mono/stereo, 24-bit)
  _speech_48k.wav         BS-RoFormer vocals stem (all speakers) — QA / alternative input for ASR
  background_48k.wav      the gated bed: master where nobody speaks, instrumental under speech
  speaker_00_48k.wav      mono, silence where inactive, sorted by total speech time
  speaker_01_48k.wav
  diarization.rttm        SPEAKER <file> 1 <start> <dur> <NA> <NA> speaker_00 <NA> <NA>
  metadata.json           see below
```

`GET /v1/jobs/{id}/files/{name}` serves them once the job is `done`; the job result's `tracks`
lists the names. (`report.html`, the per-speaker timeline page, is off for jobs:
`output.write_html_report`.)

`metadata.json` keys:

- `segments`: `{speaker_00: [{start, end}, …], …}` — final speech turns per speaker, seconds on the master
  timeline. Feed these to ASR if you want turn-level transcripts.
- `overlaps`: regions where ≥ 2 speakers were active.
- `regions`: what was written where (`single_speaker`, `overlap` = TSE output, `uncertain` = overlap left mixed).
- `speaker_files`, `background`, `speech_stem`, `master`: file map.
- `summaries`: per-speaker totals.

## Caching and resume

Separation stems and diarization results are cached under `cache.dir` keyed by the master file
hash and the model settings (checkpoint, windows, gate, output subtype), so re-running with
different downstream options (TSE, padding, enhancement) skips the expensive stages. The cache
keeps its own copy of the stems (`separation/<key>.speech.wav`, `.background.wav`) and hard-links
them into the output directory of whichever run hits, so a job directory can be deleted (the
service does that when a client deletes its job) without touching the entry; the service
prunes entries unused for `JOBS_RESULT_TTL_H` together with expired jobs. `pipeline.force: true` recomputes everything. The service keeps its cache in `JOBS_DIR/cache`.

## Evaluation suite

```bash
python -c "from audio_intel.separate.evaluation.suite import generate_synthetic_suite; generate_synthetic_suite('./eval_data')"
python -c "from audio_intel.separate.evaluation.suite import run_suite; print(run_suite('./eval_data', './eval_output'))"
```

Scenarios A–I are synthetic tones and only check that the pipeline runs and stays sample-aligned; they
use stub models. Scenario J expects a real 60+ minute recording that you supply.

## Hardware notes

Defaults assume one **RTX 5090** (32 GB VRAM):

- inside the service the separation models are the `separation` model group, unloaded by
  `UNLOAD_IDLE_MODELS` like the others (`device.unload_idle_models` in the YAML is ignored there)
- a 479 s three-speaker interview through `separate=true` (with `wespeaker`, measured with
  the 3.1 models: pyannote and SepFormer): 65 s, 12.1 GB peak VRAM
- BS-RoFormer on a 165 s 48 kHz stereo file: 23–25 s, 1.6 GB allocated / 2.9 GB reserved at
  peak; the checkpoint (640 MB) downloads on the first job
- the pipeline without ASR on 2–4 speaker dialogues of 1.5–2.5 min: 10.9 s per minute of
  audio, of which BS-RoFormer 9.3 s, Nemotron-3 0.1 s, the voice profiles 0.15 s, and the
  tracks with MossFormer2 on the overlap regions 1.25 s (0.6 s with SepFormer); 2.6 GB of
  torch memory at peak. Nemotron-3 takes an hour of audio in one call (2.6 s, 0.8 GB)
- the weights: Nemotron-3 400 MB, MossFormer2 670 MB, downloaded on the first job
- RAM: the 16 kHz speech stem is held in memory (about 230 MB per hour); the master is streamed

CPU works for everything but is 20–50x slower.
