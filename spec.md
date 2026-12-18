# own-tts — Ukrainian voice-cloning TTS (spec)

## Purpose
A local tool that speaks Ukrainian text in the cloned voice of a specific Ukrainian actor, with
controllable emotion. It is the TTS stage of a larger AI film-dubbing pipeline, so output must be
natural, stable across a whole film, and controllable per line.

## Goals
1. **Natural Ukrainian speech**: correct stress, natural prosody, no Russian phonetics or accent.
2. **Consistent speaker identity**: one voice for the whole output, no drift between sentences.
3. **Clean audio**: no distortion, "overload", metallic or codec artifacts.
4. **Explicit emotion control** per line: `emotion` + `intensity` (+ `speed`), see below.
5. **Runs locally** on Apple Silicon now; later a Docker image with an HTTP API on a Linux GPU server.
6. **Dubbing-ready**: per-segment synthesis, batch (SRT/JSON) mode, duration control, reproducible runs.

## Non-goals (for now)
Translation, lip-sync, mixing with the M&E track (other pipeline stages).

## Project layout
```
spec.md
texts/                    test texts (test-uk.txt, test-uk-annotated.txt with U+0301 stress marks)
tools/                    all scripts (see "Tools")
data/actor/
  youtube/                original audio of the target actor's videos (+ uk subtitles, sources.json)
  vocals/                 Demucs vocal stems of the same files (music removed)
  segments/               2–12 s phrases, 24 kHz mono, one file per phrase
  metadata.jsonl          one line per phrase: text, speaker_sim, music_leak, duplicate_of, usable, pitch, loudness, rate
  reference/              earlier test voice (a laptop review vlogger, NOT the target actor)
samples/                  listening results, one folder per experiment
.runtime/                 venvs + models (not code): holos (TTS), enhance (Resemble Enhance, Demucs),
                          label (ASR, VAD, ECAPA, emotion models), asr-uk (Whisper uk), models/
.mimvox-source/           Mimvox source, used only for its Holos worker and Ukrainian text normalization
.venv/                    yt-dlp + ffmpeg
```

## Findings so far
| What | Verdict |
|---|---|
| **Holos** (StyleTTS2-like, MIT, Ukrainian with exact stress) | **Chosen engine.** Best Ukrainian. |
| **Resemble Enhance** on Holos output | **User's favourite version** (removes the "dirty/overloaded" sound). |
| DeepFilterNet, VoiceFixer | Rejected (no effect / changes the voice). |
| Zonos3 | Rejected: speaker drifts between sentences, Russian accent. Deleted. |
| Qwen3-TTS uk | Rejected: Russian-based fine-tune, frequent mispronunciations. Deleted. |
| Emotion via Holos prosody half taken from the actor's own clips | **Best emotion approach so far** (user liked it). |
| Emotion via manual pitch/energy/speed tweaks | Only mild values work: pitch range ×1.6 distorts; low pitch + low energy sounds robotic; speed 0.9 is good. |
| Emotion vectors from the Polish nEMO dataset | **Rejected by the user** (unnatural). Deleted. Non-commercial license anyway. |

**Ceiling:** Holos was trained on read speech, so it cannot *act*. Real gains need either
(a) fine-tuning on emotional data of the target person, or
(b) speech-to-speech: a human performs the line, voice conversion (Seed-VC / RVC) gives the actor's timbre.

## Target actor dataset (Bohdan Stupka, first batch)
8 YouTube videos, 13 min of audio, mostly poetry recitation, 5 of them with background music.
Pipeline (`tools/build_dataset.py`): Demucs vocals → Silero VAD phrases → Whisper-uk text →
ECAPA speaker check (other people: `speaker_sim < 0.3`) → duplicate removal (the poem "Крила" is in 4 videos) →
pitch / loudness / rate. Result: **57 usable phrases, 4.5 min** (from 94 phrases, 7.3 min).

Known gaps:
- **Transcripts are poor** (archival recordings, poetry). For fine-tuning, the texts must be corrected
  or replaced with the original poem texts.
- **Emotion labels are missing.** The emotion models (emotion2vec+, audeering arousal/valence) could not be
  downloaded: the Hugging Face file CDN timed out. The script now refuses to run emotion2vec without its weights
  (FunASR silently runs random weights otherwise).
- **Narrow emotional range:** recitation only (solemn/declamatory ↔ quiet/intimate). There is no anger, joy or fear yet.
- 4.5 min is enough for zero-shot references, but too little for fine-tuning. The target is ≥ 15–30 min of clean speech.

Clone test (`tools/clone_test.py`, `samples/03-stupka-first-test/`): Holos + Resemble Enhance.
The ASR reads all versions correctly. ECAPA similarity to Stupka is 0.39–0.56. For comparison, real Stupka phrases
score 0.65 and an unrelated voice scores 0.10. Remaining music in the reference did not measurably hurt.

## Second test speaker: Iryna (Irma) Vitovska, one interview
46-min radio interview with Serhiy Zhadan (Радіо Хартія). The video has an English AI auto-dub track that YouTube
serves by default: always download the original `uk` track (`-f "ba[language^=uk][format_note*=original]"`).
`build_dataset.py --speakers 2` clusters ECAPA windows (1.5 s, hop 0.5 s) into 2 voices and cuts phrases at speaker
changes. Zhadan (134 Hz, intro "мене звати … Жадан") is separated cleanly: similarity 0.02–0.08 to the target.
**Vitovska: 272 phrases, 36.6 min.** Labels: neutral 90, happy 62, sad 28, disgusted 16, fearful 11, angry 1,
surprised 0.

Emotion library test (`tools/emotion_library_test.py`, `samples/04-vitovska-emotion-library/`): one Holos reference
per emotion, built from her own phrases with that label. ECAPA similarity of the clones to her is 0.38–0.55. For
comparison, her real phrases score 0.86 and Zhadan scores 0.08. Lines for a female speaker use feminine verb forms
(`texts/emotion-lines.json`).

Note: ECAPA is ~30x slower on CPU than on MPS with this torch build, so the pipeline runs it on MPS.

## Film dubbing test (English original → Ukrainian TTS)
Clip: *Night of the Living Dead* (1968, public domain), 68 s from 00:28:50 (archive.org), in `data/film/nold/`.
Barbra's monologue, calm → hysterical, plus one male line. Pipeline:
1. Demucs splits dialogue / music+effects (`sep/`). Check: the music+effects stem sits 36–40 dB below the dialogue and
   its speech band does not follow the dialogue (correlation 0.1), so no audible English leaks into it.
2. `film_analyze.py`: exact phrase bounds from Silero VAD on the dialogue stem (pauses ≥ 0.2 s split phrases; 27
   phrases, 0.6–3.6 s). English words come from Whisper large-v3-turbo word timestamps (on CPU; they hang on MPS).
   Each word goes to the phrase it overlaps most. Emotion2vec label + arousal are measured per phrase.
3. `dub-uk.json`: the localization, one Ukrainian line per phrase id, written to the phrase length (~4–5
   syllables/s). It also sets the speaker and an emotion tag. Phrases with no line (sobs, breaths) keep the
   original sound.
4. `film_dub.py`: every line lasts exactly as long as its phrase: Holos `speed` (0.75–1.5) first, then a small
   time-stretch, then it is placed at the phrase start and matched to its loudness. `report-*.json` flags lines whose
   translation needs rewriting. Check: 100% of the dub's sound falls inside the original phrase bounds.
5. `split_room_tone.py`: Demucs (a music model) puts room tone, breaths and rustle into "vocals". Between lines
   its "no_vocals" stem was at −55 dB against −44.6 dB in the original, so the dub had dead silence there.
   DeepFilterNet3 splits the vocals stem into speech + residual. The residual still carries intelligible English
   inside phrases, so it is used only between phrases. Under phrases a room-tone fill (noise with the average
   spectrum of the quiet between-phrase residual) takes its place. Result: −44.3 dB between lines against −43.2 dB
   in the original.
   Better bed: Bandit v2 (`separate_cinematic.py`, film-trained speech/music/sfx; 1 min CPU for 68 s) keeps the room
   and effects *under* lines too (−32 dB in phrases against −58 dB for the room-tone fill). But it files screams under
   sfx: Whisper reads "And he grabbed me!" from its background. So `split_room_tone.py` uses the Bandit bed except in
   phrases where it is not ≥ 10 dB below Bandit's speech (9 of 27: the screams and some whispers), which get the
   room-tone fill. Whisper finds no English in the result.
6. Resemble Enhance on the dialogue, then `film_mix.py` → `dub/dubbed-*.mp4` over `sep/room/background.wav`.

Lessons: the first version placed each line at the start of 2–15 s Whisper chunks, which caused no sync at all. Lines
must follow the actress's own phrases. Phrases under ~0.8 s need a 1–2 syllable translation. Emotion labels on the
English original are also noisy: the calm opening is labeled "happy", and one scream is labeled "happy". Arousal finds the screams (0.93–0.96).

Heavy steps run through `tools/heavy.sh` (nice 19, `TTS_THREADS`=7 of 10 cores, MPS memory cap 0.8). The load is
mostly CPU: Resemble Enhance otherwise takes every core.

## Emotion control (interface to build)
```bash
tts --voice stupka --emotion anger --intensity 0.7 --speed 1.0 --text "..." --out line.wav
```
Batch: JSON/SRT list of `{id, text, emotion, intensity, speed, variant}`.
`emotion` = a preset from the actor's emotion library (reference phrases per emotion);
`intensity` = interpolation between the actor's neutral and emotional prosody; `variant` = which reference phrase.

## Requirements
- Ukrainian text front-end: numbers, dates, currency, abbreviations; stress (auto + manual `+`/U+0301); apostrophes.
- Sentence-level synthesis with shared speaker conditioning; pauses between sentences.
- Quality gates per line: ASR round-trip (WER/CER), speaker similarity (ECAPA), clipping/loudness; best-of-N.
- Reproducible: pinned deps (uv), recorded model versions; output marked as AI-generated.
- **Licensing for the product:** Holos, ukrainian-word-stress, ipa-uk and Resemble Enhance are MIT. **Mimvox code is
  PolyForm Noncommercial**: the product must not ship it, so the text normalization must be rewritten.

## Roadmap
1. Re-run emotion labeling when the HF CDN works. Correct the transcripts (or align them to the original texts).
2. Collect more of the actor (target ≥ 15–30 min), with varied emotions (films, interviews, plays).
3. Build the emotion library + CLI/JSON interface above, on Holos + Resemble Enhance.
4. Fine-tune Holos on the actor's data (rented NVIDIA GPU). Compare with speech-to-speech (Seed-VC / RVC).
5. Own text normalization (replace Mimvox code); FastAPI service; Docker image (GPU for Resemble Enhance).

## Pipelines (`tools/pipeline.py`)
```bash
python3 tools/pipeline.py dataset vitovska --url URL [--url URL ...] [--speakers 2] [--library]
python3 tools/pipeline.py dub nold --source URL|FILE --start 00:28:50 --dur 68 [--enhancer sidon|resemble|none]
```
- **dataset** → `data/<name>/`: download (the original uk track; a download archive skips known videos) → Demucs
  vocals → `build_dataset.py` → (`--library`) one Holos reference per emotion in `voices/<name>/`, registered in
  `voices.json`.
- **dub** → `data/film/<name>/`: cut → Demucs → Bandit v2 → `film_analyze.py` → `dub-uk.template.json` (English text,
  length and syllable budget for each phrase). The run stops here. Translate the template into `dub-uk.json`, then
  run the command again: tts → enhance → bed → mix → `dub/dubbed-directed.mp4`. Editing `dub-uk.json` later re-voices
  and re-mixes automatically.
- A step is skipped when its output exists; `--redo step` reruns it and the steps after it. Heavy steps go through
  `heavy.sh`.
- `voices.json` is the voice registry: a name maps to an emotion-reference folder or to one reference file.
- Tested end to end on 2026-12-17: a fresh run of the Night of the Living Dead clip (the analysis reproduced the same
  phrases), and a one-video dataset.

## Speech enhancers (for TTS artifacts)
| Tool | Kind | License | Status |
|---|---|---|---|
| Resemble Enhance | denoise + generative enhancer | MIT | in use |
| Sidon v0.1 (sarulab, 2025) | re-synthesis from cleaned w2v-BERT 2.0 features + vocoder (Miipher-2-like, Adobe-Enhance-like), multilingual | MIT | tested on the Night of the Living Dead dub: best intelligibility, lowest similarity (below) |
| MossFormer2 SE/SR 48k (ClearerVoice-Studio) | denoise + super-resolution | Apache-2.0 | candidate |
| DeepFilterNet3 | noise only | MIT/Apache | used for room tone, not artifacts |

On the 26 dubbed lines (Vitovska voice), similarity is ECAPA to her real phrases and ASR error is Whisper-uk against the
Ukrainian text: raw Holos 0.42 / 9%, Resemble Enhance 0.36 / 17%, Sidon 0.33 / 8% (3.5 min CPU for 68 s at low
priority). Both enhancers move the voice away from her. Sidon keeps it intelligible; Resemble does not. Chosen by ear (2026-12-17): Sidon, now the pipeline default. Compared
(`dub/dubbed-directed.mp4` vs `dub/dubbed-sidon.mp4`).

## Tools
| Script | Env | Purpose |
|---|---|---|
| `build_dataset.py` | label | long recordings → labeled phrase dataset |
| `clone_test.py` | holos | clone the actor from dataset phrases, one reference per style |
| `emotions_actor_clips.py` | holos | 6 emotions via prosody from the actor's own clips + mild tweaks |
| `enhance_batch.py` | enhance | Resemble Enhance on files → `enhanced/` |
| `run-holos.py`, `pool-holos-reference.py` | holos | Holos via the Mimvox worker (original Codex path) |
| `film_analyze.py` | label | English film clip → timed lines + emotion/arousal |
| `film_dub.py` | holos | Ukrainian lines → timed dialogue track (directed / auto emotion) |
| `film_mix.py` | label | dialogue over the music/effects stem → mp4 |
| `split_room_tone.py` | enhance | restore room tone/ambience that Demucs put into the vocal stem |
| `separate_cinematic.py` | label | Bandit v2 speech/music/sfx separation (code cloned to .runtime/src/bandit-v2) |
| `pipeline.py` | any python3 | the two pipelines above |
| `restore_sidon.py` | label | Sidon speech restoration → `sidon/` |
| `heavy.sh` | any | run a heavy step at low priority with a thread cap |
| `check-speech.py` | holos | Whisper-uk transcription for intelligibility checks |
