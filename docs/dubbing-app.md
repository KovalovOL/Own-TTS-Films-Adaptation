# Dubbing app: architecture plan

Status: plan, 2026-12-17. Scope: a self-contained app that takes a film fragment (tests: ≤ 1 min, English),
analyses it, localizes it into Ukrainian with an LLM on Groq under per-line timing constraints, voices it with
an existing TTS voice and returns the dubbed video. Training voices is out of scope (separate use case); this app
only **consumes** voice models from storage.

Everything here is a re-packaging of the pipeline proven in `tools/pipeline.py dub` on `data/film/nold`
(sync, Bandit hybrid bed and Sidon chosen by ear), plus a new localization stage.

## 1. Why docker compose with several containers

| Reason | Detail |
|---|---|
| Conflicting environments | Holos and Sidon/Bandit/Whisper use torch 2.11; Resemble Enhance and DeepFilterNet pin torch 2.2.2. One image would need several venvs anyway. |
| Independent GPU and memory budgets | Separation, TTS and enhancement are the heavy steps; each worker gets its own GPU reservation and concurrency of 1, so the box never overloads (the laptop freeze lesson). |
| Replaceable stages | Swapping Holos for a fine-tuned model, or Sidon for another enhancer, means changing one image. |
| Scale | More TTS workers can be added without touching the others. |

Cost: artifacts travel through object storage instead of local paths, and there are ~7 images to build.
That is ordinary work, no blocker. The light services share one small Python base image.

## 2. Services

```
                 ┌──────────────┐
  browser ──────►│  web (UI)    │  upload, review/edit translation, play result
                 └──────┬───────┘
                        │ REST
                 ┌──────▼───────┐       ┌──────────────┐
                 │  api         │──────►│  postgres    │  jobs, steps, lines, voices
                 │ (orchestr.)  │       └──────────────┘
                 └──────┬───────┘       ┌──────────────┐
                        └──────────────►│  minio (S3)  │  job artifacts + model registry
                                        └──────▲───────┘
   workers poll postgres for their step, read/write artifacts in S3:
   ┌───────────┬───────────┬────────────┬───────────┬───────────┬──────────┐
   │ w-media   │ w-separate│ w-analyze  │ w-localize│ w-tts     │ w-enhance│
   │ ffmpeg    │ Demucs    │ Silero VAD │ Groq LLM  │ Holos +   │ Sidon    │
   │ cut, mix, │ Bandit v2 │ Whisper    │ validator │ fit to    │ (48 kHz) │
   │ mux       │ DFN3, bed │ emotion,   │           │ slot      │          │
   │ CPU       │ GPU       │ speakers   │ CPU, net  │ GPU       │ GPU      │
   │           │ torch 2.2 │ GPU/Groq   │           │ torch 2.11│torch 2.11│
   └───────────┴───────────┴────────────┴───────────┴───────────┴──────────┘
```

| Service | Image base | Contents | Source in this repo |
|---|---|---|---|
| `web` | node or static | SPA: upload, job progress, line table editor, A/B player | new |
| `api` | python-slim | FastAPI, job state machine, presigned S3 URLs, auth token | new (logic of `tools/pipeline.py`) |
| `postgres` | postgres:17 | jobs, steps, lines, voices | — |
| `minio` | minio | S3 buckets `jobs`, `models` | — |
| `w-media` | python-slim + ffmpeg | cut/re-encode, extract wav, final mix and mux | `pipeline.py` cut, `tools/film_mix.py` |
| `w-separate` | cuda + torch 2.2.2 | Demucs htdemucs, Bandit v2 (vendored at pinned commit), DeepFilterNet3, room-tone bed | `separate_cinematic.py`, `split_room_tone.py` |
| `w-analyze` | cuda + torch 2.11 | Silero VAD phrases, Whisper words, emotion2vec, arousal, ECAPA speaker clustering | `film_analyze.py` |
| `w-localize` | python-slim | Groq client, prompt, validator, retry loop | new |
| `w-tts` | cuda + torch 2.11 | Holos, stress/IPA, text normalization, slot fit | `film_dub.py` |
| `w-enhance` | cuda + torch 2.11 | Sidon (CUDA TorchScript from the same HF repo) | `restore_sidon.py` |

Orchestration: no extra broker. The `steps` table is the queue; a worker takes work with
`SELECT … WHERE kind=$1 AND state='queued' FOR UPDATE SKIP LOCKED`. The api advances the state machine
when a step finishes. Redis/Celery can be added later if needed.

Device: every worker picks `cuda` → `mps` → `cpu` at start (today 9 places hard-code `mps`/`cpu`).
Docker on macOS has no GPU, so compose has a `cpu` profile for local development (slow but works)
and a `gpu` profile (`deploy.resources.reservations.devices`) for a Linux NVIDIA server.

## 3. Pipeline of one job

All paths are in S3 bucket `jobs/<job_id>/`.

| # | Step | Worker | Input → output | Notes |
|---|---|---|---|---|
| 1 | ingest | w-media | upload → `input.mp4`, `audio.wav` (48 kHz) | limit 60 s in test mode; re-encode h264 |
| 2 | separate | w-separate | `audio.wav` → `sep/vocals.wav`, `sep/bandit/{speech,music,sfx}.wav` | Demucs + Bandit |
| 3 | analyze | w-analyze | vocals → `analysis/lines.json` | VAD phrases (exact start/end), Whisper words per phrase, emotion/arousal, f0, speaker cluster |
| 4 | bed | w-separate | sep + lines → `bed.wav` | Bandit hybrid + room tone gated by phrase (current `split_room_tone.py`) |
| 5 | cast | api + UI | speaker clusters → character → voice id | user maps "S1 → Barbara → vitovska"; auto-default by gender |
| 6 | localize | w-localize | lines + cast + scene note → `loc/uk.v1.json` | see section 4 |
| 7 | review | UI | edit `uk`, emotion, speaker → `loc/uk.vN.json` | optional; "auto-approve" flag for tests |
| 8 | tts | w-tts | approved lines + voices → `tts/line-NN.wav`, `tts/report.json` | speed 0.75–1.5 + stretch, exact slot length |
| 9 | refit loop | api → w-localize → w-tts | lines with speed > 1.3 or stretch > 1.15 | LLM asked to shorten to N syllables; max 2 rounds |
| 10 | enhance | w-enhance | `tts/*.wav` → `enh/*.wav` | Sidon |
| 11 | mix | w-media | `bed.wav` + `enh/` + `input.mp4` → `out/dubbed.mp4`, `out/dialogue.wav` | level matched to original phrase |

Steps 4 and 6 run in parallel after 3. Re-running a step invalidates only the steps after it
(same idea as `--redo` in `pipeline.py`). Editing one line in review re-voices only that line.

Rough time for 60 s on one NVIDIA GPU (estimates, to be measured): separate ~20 s, analyze ~15 s,
localize ~3 s, tts ~20 s, enhance ~15 s, mix ~5 s.

## 4. Localization stage (Groq)

### Model choice

Measured on the 26 lines of `data/film/nold` (one request per scene, slot data per line):

| Model on Groq | Time | Result |
|---|---|---|
| `qwen/qwen3.8-27b` | 1.4–2.6 s | Natural spoken Ukrainian, correct female verb forms when the speaker is given, 2–4 lines of 26 over the syllable budget, ~80–85% budget fill. One of three runs returned invalid JSON. One russism (`Спокойно`) when gender was not given. |
| `openai/gpt-oss-120b` | — | Failed both runs: invalid JSON (`json_validate_failed`, then truncated output). |
| `openai/gpt-oss-20b` | 2.6 s | Dropped 11 of 26 lines, wrong gender (`я сказав` for a woman), literal phrasing. |

Choice: **`qwen/qwen3.8-27b`** as the main model. No model returns a perfect fit on its own, so the
reliability comes from code around it (below), not from the model. `gpt-oss-120b` stays as a configurable
fallback once its JSON handling is fixed (structured output via schema, not `json_object`).

Groq also serves `whisper-large-v3-turbo`: the analyze step can use it instead of local Whisper
(faster, no GPU), with local Whisper as fallback. Audio of the clip then leaves the server — a
per-deployment switch.

### Request

One request per scene (≤ 1 min fits easily in 131k context). Per line:
`id, start, end, dur, max_syllables = round(dur × 4.5), en, speaker (character + gender), detected emotion,
prev/next line ids`. Plus a scene note from the user (who is who, tone) and a glossary (names, terms).

Output schema: `{id, uk, emotion, note}`; emotion from the voice library set
(`neutral, happy, sad, angry, fearful, surprised, whisper`).

### Validator (code, not LLM)

1. JSON schema; every input id present, no extra ids. Invalid → retry whole request (max 3).
2. Syllables (count of Ukrainian vowels) ≤ `max_syllables`; < 50% of budget flagged as too short.
3. Russian letters/forms (`ы э ъ ё`, list of common russisms) → reject line.
4. Gender agreement heuristic for first-person past tense (`-в` vs `-ла`) against speaker gender.
5. Failed lines only are sent back with the reason ("13 syllables, max 8, shorten") — max 2 rounds,
   then the line is marked `needs_review`.

After TTS the real measured fit (step 9) feeds the same loop: the true constraint is the voiced
length, syllables are only the first estimate. The 4.5 syl/s rate should be calibrated per voice.

## 5. Voice and model storage (S3)

Yes, a voice model is files, and S3 (MinIO locally, any S3 in the cloud) is the right place.
What a "voice" contains depends on the model type, so the registry stores a manifest plus files:

```
models/
  voices/<voice_id>/<version>/
      manifest.json          # type, engine, engine version, gender, languages, license/consent ref, sha256 of files
      refs/neutral.wav       # zero-shot Holos today: reference clips per emotion
      refs/sad.wav …
      checkpoint.safetensors # future fine-tuned model (from the training use case)
      config.json
  engines/<name>/<version>/  # third-party weights mirrored and pinned: holos, sidon, bandit, whisper, emotion2vec …
```

`manifest.json` example:

```json
{"voice_id": "vitovska", "version": "2026-12-17", "type": "holos-zero-shot",
 "engine": "holos@<commit>", "gender": "female",
 "emotions": {"neutral": "refs/neutral.wav", "sad": "refs/sad.wav", "fearful": "refs/fearful.wav"},
 "consent": "contract-ref", "files": {"refs/neutral.wav": "sha256:…"}}
```

- The training use case publishes a new version; this app only reads. `postgres.voices` keeps
  `voice_id → current version`, so rollback is a pointer change.
- Workers cache by sha256 on a local volume and download only on a miss (models are ~8 GB in total;
  never baked into images).
- Precomputed embeddings (VoiceEncoder vector per emotion) can be stored next to refs to save time.
- Buckets are private; access through service credentials. Consent metadata travels with the voice.

## 6. Data model (postgres)

- `jobs(id, created, state, source_name, duration_s, settings jsonb)`
- `steps(job_id, kind, state, attempt, started, finished, error, worker)`
- `lines(job_id, line_id, start, end, en, speaker_cluster, character, emotion_detected, arousal,
  uk, emotion, voice_id, status, tts_speed, tts_stretch, version)`
- `characters(job_id, cluster, name, gender, voice_id)`
- `voices(voice_id, current_version, gender, manifest jsonb)`

## 7. Configuration and secrets

- `.env` (never committed): `GROQ_API_KEY`, S3 and DB credentials. In production: docker secrets.
- `LOC_MODEL=qwen/qwen3.8-27b`, `LOC_FALLBACK_MODEL`, `ASR_BACKEND=local|groq`, `ENHANCER=sidon|none`,
  `MAX_CLIP_S=60`, `SYL_PER_S=4.5`.

## 8. Known gaps and risks

| Item | Plan |
|---|---|
| Speakers | Pitch-based guess fails on whispers. ECAPA clustering + manual mapping in UI for MVP; pyannote diarization later. |
| Overlapping speech | Phrase = one speaker; overlaps are flagged for review. |
| Text normalization | Holos uses Mimvox `omnivoice_text._uk` (PolyForm Noncommercial) — rewrite before any commercial use. |
| Arousal model | audeering dimensional model is likely CC BY-NC-SA — replace or drop for commercial use. |
| Bandit weights | CC BY-SA 4.0 — attribution required. |
| Groq availability | Model ids change; model is a config value, fallback model, retries with backoff. |
| Lip-sync | Only phrase boundaries are matched; mouth movement (visemes) is out of scope. |

## 9. Delivery order

1. Refactor tools into a shared package `dubcore` (device autodetect, S3 I/O, step interface) — tools keep working on the Mac.
2. `w-localize` + validator + CLI test on `nold` (Groq only, no docker needed).
3. Compose skeleton: postgres, minio, api, `w-media`; job state machine end to end with stub workers.
4. Heavy workers one by one (`w-analyze`, `w-separate`, `w-tts`, `w-enhance`), CPU profile on the Mac.
5. Web UI: upload, cast mapping, line editor, player.
6. GPU profile on a Linux server; measure times; tune concurrency.

## 10. Implementation status (2026-12-17)

Built in `dubbing/` (how to run: `dubbing/README.md`). Changes against the plan above:

- **Transport**: files through S3, state and queue in Postgres; no RabbitMQ (reasons in `dubbing/README.md`).
- **S3 server**: SeaweedFS instead of MinIO (MinIO no longer publishes free images). Code uses any S3.
- **Load limits** after the laptop froze in the first run: one heavy step per machine (Postgres advisory lock),
  models freed after each step (and inside analyze after each model), torch threads on Apple silicon = P-cores − 1
  (with 8 threads Whisper's matmul stalled on the M4), MPS memory cap 0.5 of RAM, `nice 19`.
- **Speakers**: ECAPA + average-linkage clustering cut at cosine distance 0.85, then merging of close centroids
  and folding of small clusters (measured: same speaker 0.26 mean similarity, different 0.06). On the test clip:
  Barbara 21 phrases, Ben 1 — correct.
- **First full run** of the test clip (60 s) on the MacBook (M4, 16 GB): ~4.5 min from analysis to video with the
  limits on; Groq calls ~1–3 s each; 4 of 5 too-long lines rewritten by the refit step.
- **Localization request = the whole dialogue** (2026-12-17, user request): every call (first pass, validator
  fixes, refit after voicing) carries a screenplay of the scene plus all slots with time window, length, pause
  before, whether the sentence continues from the previous slot, English word count (`target_words`) and
  syllable budget; the model returns every slot. Word count close to the original is a soft check (±30%).
- **Video in the monitor**: the file endpoint serves HTTP Range (206) with Content-Length, and the player is no
  longer re-created by the 2 s polling.
