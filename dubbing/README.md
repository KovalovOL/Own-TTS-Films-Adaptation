# Dubbing app

A film fragment (English, ≤ 60 s in test mode) in, a video dubbed in Ukrainian out. The plan and the reasons are in
[docs/dubbing-app.md](../docs/dubbing-app.md); this file is how to run it and where things are.

## Layout

```
dubbing/
  dubcore/                 shared library of every service
    hardware.py            what CPU/GPU is there, which device each model runs on, load limits
    pipeline.py            the steps, their dependencies and services (edit here to change the pipeline)
    queue.py, schema.sql   jobs, steps, workers in Postgres; the steps table is the work queue
    storage.py             S3 / local-folder storage (factory); every file between services goes here
    models.py              model registry in the models bucket (voices, engine weights)
    eta.py                 time estimates for the web page
    worker.py              base worker: claim a step, run it, report progress/device, limits
    audio.py               ffmpeg-based audio I/O
  services/
    web/        web interface: page (static/index.html) + JSON API (FastAPI)  no torch
    media/      ingest (cut, extract audio), mix (bed + dialogue, mux)      ffmpeg
    localize/   LLM localization: ai/ factory + profiles.toml, prompts/*.md, validate.py, engine.py
    separate/   Demucs + Bandit v2 (separate), DeepFilterNet room tone (bed)   torch 2.2
    analyze/    VAD phrases, Whisper words (asr.py factory: local|groq), speakers, emotions   torch 2.11
    tts/        Holos voice fitted to each phrase slot (engines.py factory by voice type)    torch 2.11
    enhance/    Sidon voice restoration                                      torch 2.11
  scripts/
    run-native.sh          run a worker on this machine (Mac: the only way to use the Apple GPU)
    seed_models.py         publish the project's voices and engine weights into the registry
  docker-compose.yml       postgres, s3 (SeaweedFS), web, all workers; docker-compose.gpu.yml for NVIDIA
```

## How services talk

- **Files** (video, stems, voice lines, models): object storage, bucket `jobs/<job_id>/…` and `models/…`.
- **State and work queue**: Postgres. A step becomes `queued` when its dependencies are `done`; a worker of that
  service claims it with `FOR UPDATE SKIP LOCKED`. A worker that dies is detected by its heartbeat and the step is
  taken again (max 3 attempts). No RabbitMQ: at this scale it adds a component without adding anything —
  messages would carry only ids, the state has to be in a database for the web page anyway, and a queue + DB pair
  would need to be kept consistent. If one day there are hundreds of workers, `queue.claim` is the one place to swap.

## Run on a Mac (development)

```bash
cd dubbing && docker compose up -d                 # postgres, s3, web, media, localize
.runtime/app/bin/python dubbing/scripts/seed_models.py   # once: voices + Holos + Bandit weights into the registry
dubbing/scripts/run-native.sh separate             # each in its own terminal (or background)
dubbing/scripts/run-native.sh analyze
dubbing/scripts/run-native.sh tts
dubbing/scripts/run-native.sh enhance
open http://localhost:8000                          # web page; "New job" uploads a clip
```

`GROQ_API_KEY` is read from the repository's `.env` (never committed).

## Run on a Linux GPU server

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu126 \
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile workers up -d --build
```

## Load limits (the machine must stay usable)

| Setting | Default | Meaning |
|---|---|---|
| `DUB_HOST_SLOTS` | 1 | heavy steps running at the same time on one machine, across all workers |
| `DUB_KEEP_MODELS` | 0 | 0 = free models after each step (idle workers hold ~200 MB); 1 = keep (GPU server) |
| `DUB_CPU_SHARE` | 0.8 | share of physical cores for torch threads; on Apple silicon at most P-cores − 1 |
| `DUB_MPS_SHARE` | 0.5 | Apple GPU memory cap (it is shared with system RAM) |
| `DUB_GPU_SHARE` | 0.8 | CUDA memory fraction per process |
| `DUB_DEVICE`, `DUB_DEVICE_<MODEL>` | auto | force a device, e.g. `DUB_DEVICE_WHISPER=cpu` |

`nice -n 19` is applied by `run-native.sh`. Device choice per model and the reason are shown on the web page.

## Changing things

- **Localization model**: add a `[profiles.<name>]` block to `services/localize/dub_localize/ai/profiles.toml` and
  set `[chain] main`, or `LOC_PROFILE=<name>`, or `settings.loc_profile` per job. A new API kind = a class in
  `ai/providers/` with `@register("…")`.
- **Prompts**: `services/localize/dub_localize/prompts/*.md` (see the README there). In Docker the folder is
  mounted, so edits apply to the next request.
- **Voices**: `ModelStore.publish_voice()` (see `scripts/seed_models.py`); a new voice type needs an engine class
  in `services/tts/dub_tts/engines.py`.

## Keeping the workers running (2026-12-18)
`scripts/workers.sh start|stop|restart|status` keeps the native workers (separate, analyze, tts, enhance) in the
background; logs go to `.runtime/workers/<service>.log` and to Postgres (`logs` table), so the web page shows them per
worker and per step. Idle each worker holds ~150-230 MB and no CPU (models load per step and are freed after it).

## Monitor page
- Hand edits: click a Ukrainian line to edit it (or change its emotion); "Озвучити зміни" re-runs retts → enhance → mix,
  and retts voices only lines whose text/emotion/voice differs from the take in `tts/report.json`.
- Actors: "Подивитись фрагмент" plays the speaker's longest lines from the original clip.
- "Час обробки" is the sum of the steps' last runs (not wall time since the job was created).
- Time estimates come from `step_runs` (every finished run), so a re-run step keeps its history.

## Line merging (analyze)
Neighbouring phrases of one speaker with the same detected emotion become one line (gap ≤ 1.2 s, line ≤ 12 s;
settings `merge_lines`, `merge_max_gap_s`, `merge_max_dur_s`). The original pieces stay in `parts`.

## Per-job settings (web page → "Налаштування озвучки", and the new-job form)
Defined once in `dubcore/options.py`, grouped by the worker that reads them; each names the first step it affects,
so saving a change on a finished job re-runs from that step only (e.g. voice volume → mix, ~2 s). Choices that depend
on the installation come from the voice registry and from the workers (`capabilities()`: the localization models).
Per actor, the voice can be changed on the actor card (then "Озвучити зміни").

## Rewriting picked lines (web page)
Tick lines in the table and press "Переписати й переозвучити": `POST /api/jobs/{id}/rewrite` stores
`loc/rewrite_request.json` and re-runs refit → retts → enhance → mix. refit uses its own prompt
(`prompts/rewrite.*.md`): an adaptation to the slot's length, not a literal translation. Each picked line carries
`tempo` (natural length / slot, e.g. "0.66x" = had to be slowed down → longer; "1.40x" = sped up → shorter),
the direction, current and target syllables (current / tempo) and a syllable limit measured from the voicing.
The model gives 3 variants per line; the code takes the valid one nearest the target that really changes the words
and goes the right way. If none does, it asks once more listing the rejected variants and why, then keeps the old
line and the page says so. Lines off by less than a syllable are only reworded (no forced cut or padding).
