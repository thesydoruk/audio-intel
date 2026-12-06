# Model selection

Goal: per-speaker tracks + a background track, good enough for ASR and for dubbing (the speaker tracks
get replaced, the background is kept), from the recording alone: a cutscene or a trailer comes with
no voice samples and no cast list. That goal drives every choice below.

## Decision summary

| Stage                          | Default                                                                                                | Why                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Alternatives                                                                                                                                                                       |
| ------------------------------ | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Speech / background separation | **BS-RoFormer `model_bs_roformer_ep_317_sdr_12.9755`** (`audio-separator`), background = gated bed     | Measured against Demucs `htdemucs_ft` on two Fallout 4 cutscenes (48 kHz stereo): its `Instrumental` is exactly `mix − Vocals` (residual at float rounding; Demucs stems summed to −37 dB of the mix, −3.5 dB of bass missing), 12–13.5 dB less voice leaks into the bed under speech (300 Hz–4 kHz projection −39/−40 dB vs −26/−28 dB), and the vocals stem is as clean or cleaner where nobody speaks (−79 dB vs −82 dB on the intro, −54 dB vs −42 dB on the other). The bed is then the original mix wherever the vocals stem is quiet and the instrumental only under speech (`audio/bed.py`), so no re-synthesised music plays where there was no voice to remove; 165 s in 23–25 s, 1.6 GB VRAM | other `audio-separator` checkpoints (Mel-RoFormer, MDX23C) by name in `separation.model`; Demucs was the previous default and is deliberately not kept as a fallback               |
| Diarization                    | **NVIDIA `Nemotron-3-Diarization`** (transformers), whole file, + label cleanup                        | End-to-end: labels every 10 ms frame with who talks in it, overlaps included, no clustering. On short scenes with overlapped speech it gives a frame to the wrong speaker in 1.8 % of the time one person talks, against 16.7 % for pyannote community-1, and that is what decides the speaker tracks (see [the measurements](#speakers-and-overlapped-speech-what-was-measured)). 0.04 s per minute of audio, 0.4 GB; an hour in one call (chunked inside, 0.8 GB). Its weak sides: an extra label now and then, which the label cleanup merges, and at most 8 speakers a file. Run on the vocals stem so music does not confuse it                                                                    | `pyannote_community1` (the previous default; takes speaker-count hints). Sortformer v2.1 (more spurious labels), Sortformer v1 and DiariZen (CC BY-NC) were measured and not taken |
| Speaker embeddings             | **`wespeaker`** (pyannote community-1, 256-D) in the service; SpeechBrain ECAPA-TDNN in `default.yaml` | ECAPA is cheap, 192-D, good verification EER; used for enrollment/profile and to pick the right separated source, and the thresholds in `default.yaml` were tuned for it. The service uses `wespeaker` because it already holds that model for its roster, so a job loads no second model (see below)                                                                                                                                                                                                                                                                                                                                                                                                   | WeSpeaker ResNet293                                                                                                                                                                |
| Overlap detection              | **co-activity of diarization**                                                                         | The diarizer already labels overlapping speech; a second model rarely adds anything                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `pyannote/overlapped-speech-detection`, `hybrid`                                                                                                                                   |
| Voice profiles                 | **the speaker's solo frames in the file itself**                                                       | A profile decides which separated source is whose. Built from whole turns it holds both voices wherever turns touch an overlap; built from the frames where the diarizer says the speaker talks alone it does not, and it needs no long clean turn. No enrolment: nothing but the recording is needed                                                                                                                                                                                                                                                                                                                                                                                                   | `embeddings.profile_source: turns`                                                                                                                                                 |
| Overlap extraction (TSE)       | **ClearerVoice `MossFormer2_SS_16K` + joint choice of the sources by voice profile**                   | Blind 2-source separation is the right tool for a *local* overlap region. With perfect turns and a perfect choice of source MossFormer2 leaves 5.2 % word errors on the speakers' tracks where SepFormer leaves 11.8 %. The two sources are given to the two speakers of a region together, so one source never lands on both tracks                                                                                                                                                                                                                                                                                                                                                                    | `sepformer` (the previous default), `adaptive_wiener` (no model), WeSep BSRNN (needs checkpoint), SoloSpeech / MeanFlow-TSE (research, NC licenses)                                |
| Enhancement                    | **off** (optional ClearerVoice MossFormer2_SE_48K / FRCRN_SE_16K)                                      | The separator already removes the bed; enhancement colours timbre, which voice cloning / dubbing QA dislikes. Enable for noisy field recordings                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | resemble-enhance, DeepFilterNet                                                                                                                                                    |
| 16 → 48 kHz for TSE output     | **soxr** (optional ClearerVoice MossFormer2_SR_48K)                                                    | Honest upsampling; neural SR invents highs which may or may not be wanted                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | AudioSR                                                                                                                                                                            |

### Embeddings: ECAPA vs. wespeaker

Measured with `scripts/eval_separate_embeddings.py` on six 2–3 speaker interviews (8–10 min each,
RTX 5090): both backends give the same diarization (full mode does not depend on the embedder),
the same overlap decisions, and speaker tracks with ≥ 99.3 % sample agreement; leakage into other
speakers' turns differs by at most 0.02. The embedder only matters in overlap regions long enough
for target-speaker extraction, and those interviews had none. So the service defaults to
`SEPARATE_EMBEDDINGS=wespeaker` and shares the model it already holds, while `default.yaml` keeps
`speechbrain_ecapa`, whose profile thresholds were tuned for it. Rerun the script on recordings
with long overlaps before changing either default.

Since 3.2.0 the embedder does more than that comparison saw: it also decides the label cleanup
and builds the solo-frame profiles. Everything in the next section was measured with
`wespeaker` only, and `diarization.cleanup.merge_similarity: 0.6` was read from its cosines
(two different speakers reached 0.53 at most). With `speechbrain_ecapa` neither was measured.

## Speakers and overlapped speech: what was measured

Two synthetic sets with known truth, made from clean game voice lines (RTX 5090, embeddings
`wespeaker`, every variant set by config, one pipeline object for all files of a set as in the
service):

- **C**: 24 scenes of two voices: 8 in turns, 8 with a third of the speech overlapped, 8 fully
  overlapped; same-sex and mixed pairs.
- **V**: 8 video-like dialogues of 2 to 4 voices, 88 to 147 s, 5 to 16 % of the speech
  overlapped, four of them over a music or wind bed.

The measure is the word error rate of each speaker's track against that speaker's own script
(Whisper `large-v3` on the track): a voice on the wrong track, a lost line and a line doubled on
both tracks all count. "Wrong source" is the share of 8 s overlap windows where the track got
the other speaker's source.

| Diarizer             | Overlap separator | Profiles, choice of source, cleanup | WER, set C | WER, set V | Wrong source, C / V |
| -------------------- | ----------------- | ----------------------------------- | ---------- | ---------- | ------------------- |
| pyannote community-1 | SepFormer         | turns, each speaker alone, off      | 41.7 %     | 33.7 %     | 28 % / 27 %         |
| pyannote community-1 | SepFormer         | solo frames, joint, on              | 38.3 %     | 33.1 %     | 25 % / 21 %         |
| Nemotron-3           | SepFormer         | solo frames, joint, on              | 14.8 %     | 20.7 %     | 8 % / 12 %          |
| pyannote community-1 | MossFormer2       | solo frames, joint, on              | 24.3 %     | 31.7 %     | 21 % / 18 %         |
| **Nemotron-3**       | **MossFormer2**   | **solo frames, joint, on**          | **5.7 %**  | **7.1 %**  | **1 % / 6 %**       |

The first row is the previous default. Before 3.2.0 it did worse still, 52.4 % and 39.7 %: the
profile bank lived as long as the pipeline object, so in a service that had separated other
files `speaker_00` was matched against an average of every earlier file's `speaker_00`.

The last row is the code as released. The other rows, and the table below, were measured
before the separated sources were fitted back to the level of their region (see
[USAGE.md](USAGE.md#overlap-handling)). That change moves the words little: the last row was
5.7 % and 7.3 % before it, the first row on set C is 40.0 % after it. What it changes is the
level: an overlapped stretch used to come out peak-limited, about 7 dB over the voice with
MossFormer2; now it is within 0.1 dB of the voice's level in the recording (median over the
overlap regions of both sets; with SepFormer 0.8 dB under it).

What the rows say: neither new model is enough alone. Good turns with the old separator leave
the overlapped speech smeared; the new separator behind confused turns extracts the wrong
voice cleanly. For reference, the bound with perfect turns and a perfect choice of source is
5.2 % on set C with MossFormer2.

What each piece of the logic is worth with the two new models, one switched off at a time:

| Switched off                                         | WER, set C | WER, set V | What changes                               |
| ---------------------------------------------------- | ---------- | ---------- | ------------------------------------------ |
| nothing                                              | 5.7 %      | 7.3 %      | wrong source 1 % / 6 %                     |
| `tse.joint` (each speaker picks alone)               | 7.3 %      | 8.1 %      | wrong source 3 % / 8 %                     |
| `embeddings.profile_source: turns` (not solo frames) | 12.0 %     | 7.8 %      | wrong source 11 % / 7 %                    |
| `diarization.cleanup.enabled`                        | 5.7 %      | 7.3 %      | one scene of C comes out with three tracks |

Solo frames matter where the turns themselves hold two voices (set C); in set V the speakers
have long stretches alone and whole turns do nearly as well. The cleanup costs nothing in
words and removes a short extra label.

What is left: two speakers with very similar voices can get one label and so one track (one
same-sex scene of set C); a voice under a loud music bed can be split in two (one scene of V);
and of 28 one-speaker control scenes with noise, music or effects, 4 come out as two tracks
(one under traffic, three under music; the same four with the previous models).
Both sets are synthetic: clean lines at similar levels, no reverb, no shouting. Real recordings
were run too, but there is no truth to score them against.

Short takes were measured apart (3.2.1): 284 lines of one creature voice from a game, 1.3 to
3.5 s each, one speaker a file by construction. Five came out as two speakers. The diarizer
itself gives such a line to two labels, either both at once or handing it over part-way, and
no label is long enough for a voice profile, so the cleanup above has nothing to merge by:
between pieces this short the embeddings do not tell the same voice from another (median
cosine 0.02 against 0.03). What does tell is the overlap separator on the frames the two
labels share: with one voice its weaker source holds 0 to 0.6 % of the energy there, with two
real voices over 1 % in all but 3 of 280 windows. The one-voice rule
(`diarization.cleanup.one_voice_*`) reads that and joins four of the five; on 736 short windows
cut from sets C and V it merges nothing, and sets C and V, the controls and the
real recordings come out as before. Its thresholds rest on those four takes and on synthetic
overlaps, not on real short recordings of two people talking at once. Left as they were: a
take whose second label only follows the first (a line, then a laugh: one of the 284), and
growls the diarizer does not take for speech at all (two of the 284 get no speaker).

## Explicit non-choices

- **Blind fixed-N separation for the whole file** (MossFormer2_SS_16K etc.): cannot keep identities over
  a long recording with an unknown speaker count. Used only inside overlap regions.
- **Chunked diarization + re-linking as the default**: the diarizer's own view of the whole file is
  better than any hand-written Hungarian re-linking of 45 s chunks. `diarization.mode: chunked` stays
  available for recordings too long for one pass.
- **Voice samples of the cast (enrolment)**: with the voices of a scene's cast given, set C comes out at
  5.2 %, about what the file's own solo frames reach, and a clip to dub rarely comes with them.
- **ClearerVoice's own file interface for MossFormer2**: it decodes anything over two seconds in
  independent windows without matching the order of the sources between them (see
  [DEVELOPMENT.md](DEVELOPMENT.md#clearervoice-in-the-image)); the adapter calls the network itself.
- **Audio-visual TSE**: needs video of the speaker's face.
- **ASR inside this pipeline**: out of scope; outputs are designed to be fed to Whisper-class models.
  The service's separation job does exactly that after the pipeline, with its own Whisper.

## Hardware: RTX 5090

- Blackwell (sm_120) needs PyTorch built against CUDA 12.8 or newer:
  `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`.
  Plain PyPI wheels on Windows are CPU-only.
- 32 GB VRAM holds BS-RoFormer (~3 GB reserved while running), Nemotron-3 (~0.4 GB), MossFormer2 (~0.2 GB) and
  the embedding model at once;
  `device.unload_idle_models: false` is the default. Turn it on for 12–16 GB cards. In the
  service, `UNLOAD_IDLE_MODELS` governs the `separation` model group instead.
- All models run in float32; the `device.dtype` setting is reserved.

## Replacing a backend

Every stage implements an interface in `audio_intel.separate.models.base`:

- `SourceSeparator` — `separate(audio, sr) -> (speech, background)`
- `Diarizer`, `SpeakerEmbedder`, `OverlapDetector`
- `TargetSpeakerExtractor` — `extract(mixture, sr, target_embedding=, reference_audio=)`
- `SpeechEnhancer`, `SpeechSuperResolution`

Register the new class in `audio_intel.separate.models.registry` and select it from `src/separate/default.yaml`
(or a partial YAML passed with `SEPARATE_CONFIG`). The registry rejects unknown backends: a config
that names a removed one (`demucs`) fails instead of falling back.

## Licenses

| Component                       | Posture                                                                                                                                                                                 |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| BS-RoFormer (`audio-separator`) | audio-separator is MIT; the `model_bs_roformer_ep_317` checkpoint comes from the UVR model repository (community weights, no explicit licence) — check before commercial redistribution |
| NVIDIA Nemotron-3-Diarization   | Open weights under the OpenMDW 1.1 licence (model card on Hugging Face), not gated; read its terms before commercial use                                                                |
| pyannote community-1            | Open weights, gated on Hugging Face; read the model card terms (the `wespeaker` embedding model comes from this repository)                                                             |
| ClearerVoice MossFormer2_SS_16K | Apache-2.0 code and model card (`alibabasglab/MossFormer2_SS_16K`)                                                                                                                      |
| SpeechBrain ECAPA / SepFormer   | Apache-2.0 toolkit; check each model card                                                                                                                                               |
| ClearerVoice (other models)     | Apache-2.0 code; check ModelScope / HF model cards                                                                                                                                      |

Verify upstream licenses before redistributing outputs commercially.
