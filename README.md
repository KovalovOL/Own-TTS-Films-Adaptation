# Own TTS — film dubbing into Ukrainian

Upload an English film clip (up to 1 minute) and get a Ukrainian dub in voices from your voice library.

## Requirements

- macOS on Apple silicon (heavy workers run natively and use the Apple GPU) or Linux with an NVIDIA GPU
- Docker with Docker Compose
- [uv](https://docs.astral.sh/uv/), ffmpeg (`brew install uv ffmpeg`), git
- An OpenAI API key (https://platform.openai.com/api-keys) for localization; optionally a Groq key
  (https://console.groq.com/keys) as a free fallback

## 1. Configure

```bash
cp .env.example .env
```

Put your keys into `OPENAI_API_KEY` (and optionally `GROQ_API_KEY`) in `.env`. The models and their order are in
`dubbing/services/localize/dub_localize/ai/profiles.toml`.

## 2. Start the infrastructure, the web page and the light workers

```bash
cd dubbing
docker compose up -d --build        # postgres, s3, web, media, localize
```

Open http://localhost:8000.

## 3. Create the environments for the heavy workers (once)

The heavy workers need different torch versions, so each one gets its own environment under `.runtime/`
(the versions are the same as in the services' Dockerfiles). Run from the repository root:

```bash
# app: no torch (scripts, seeding the model registry)
uv venv .runtime/app --python 3.14
uv pip install --python .runtime/app -e dubbing/dubcore

# separate: Demucs, Bandit v2, DeepFilterNet (torch 2.2)
uv venv .runtime/enhance --python 3.11
uv pip install --python .runtime/enhance torch==2.2.2 torchaudio==2.2.2 "numpy<2" demucs==4.1.0 deepfilternet==0.5.6 \
    librosa==0.10.2.post1 soundfile -e dubbing/dubcore -e dubbing/services/separate
git clone https://github.com/kwatcharasupat/bandit-v2 .runtime/src/bandit-v2
git -C .runtime/src/bandit-v2 checkout d5563d9031e95fdaa3e5a73d5020b9a0df61adb6

# analyze + enhance: Whisper, VAD, emotion models, speaker embeddings, Sidon (torch 2.11)
uv venv .runtime/label --python 3.11
uv pip install --python .runtime/label torch==2.11.0 torchaudio==2.11.0 "numpy<2" transformers==5.23.0 librosa==0.11.0 \
    silero-vad==6.3 funasr==1.4.29 speechbrain==1.1.1 scikit-learn soundfile huggingface-hub faster-whisper==1.2.1 mlx-whisper \
    -e dubbing/dubcore -e dubbing/services/analyze -e dubbing/services/enhance

# tts: Holos (torch 2.11)
uv venv .runtime/holos --python 3.14
uv pip install --python .runtime/holos torch==2.11.0 torchaudio==2.11.0 holos-tts==0.4 stanza==1.15.1 librosa==0.11.0 soundfile \
    https://github.com/patriotyk/ipa-uk/archive/3faf05ec50fd4880965b6c76f8e479a4f82117f5.zip \
    https://github.com/patriotyk/ukrainian-word-stress/archive/d5b37ea0abe9711930d9c3b0b13edec5a0675512.zip \
    -e dubbing/dubcore -e dubbing/services/tts
```

## 4. Put the models and voices into the model registry (once)

Engine weights go to `.runtime/models/`:

- `.runtime/models/holos/`: `holos.pt` and `voice_encoder.pt` from https://huggingface.co/patriotyk/HolosTTS, plus the
  Ukrainian stanza resources in `stanza/`:

  ```bash
  .runtime/holos/bin/python -c "import stanza; stanza.download('uk', model_dir='.runtime/models/holos/stanza')"
  ```

- `.runtime/models/bandit-v2/checkpoint-multi.ckpt` from https://zenodo.org/records/12701995

Voices are reference recordings of real people. Use only voices whose owners have agreed. Put them where
`dubbing/scripts/seed_models.py` expects them (or edit the script), then publish everything into the registry:

```bash
.runtime/app/bin/python dubbing/scripts/seed_models.py
```

## 5. Start the heavy workers

```bash
dubbing/scripts/workers.sh start
```

When idle, they hold ~150–230 MB of RAM each and use no CPU. Other commands:

```bash
dubbing/scripts/workers.sh status
```

```bash
dubbing/scripts/workers.sh stop
```

Logs are in `.runtime/workers/<service>.log` and on the web page.

## 6. Dub a clip

On http://localhost:8000 click **Нове завдання**, drop a video and press **Почати озвучку**. The page shows progress,
the result, the actors and every line. You can edit a line or change the voice and voice only that again. Settings
can be changed per job and re-run only the steps they affect.

## On a Linux server with an NVIDIA GPU

Run everything in Docker. The heavy workers run in containers with GPU access:

```bash
cd dubbing
TORCH_INDEX=https://download.pytorch.org/whl/cu126 docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile workers up -d --build
```

This needs the NVIDIA Container Toolkit. The models and voices go into the registry as in step 4.

## On a CPU-only Linux server behind Traefik (automatic deploy)

The server keeps the app in `/opt/own-tts`: the code (copied by the deploy), `.env` and `models/` (yours, never in git).
Traefik must run with the external network `traefik-public` and the entrypoint `websecure`.

1. `/opt/own-tts/.env`: `OPENAI_API_KEY`, `GROQ_API_KEY`, `DUB_HOST` (domain or IP), `DUB_BASIC_AUTH` (login, from
   `htpasswd -nB dub`, in single quotes), `DUB_DB_PASSWORD`, `DUB_S3_SECRET_KEY` (random strings). The variables are
   described at the top of `dubbing/docker-compose.server.yml`.
2. `/opt/own-tts/models/`: `engines/holos/`, `engines/bandit-v2/` (as in step 4), `voices/vitovska/<emotion>.wav`,
   `voices/stupka/neutral.wav`.
3. Build and start, then publish the models into the registry once:

   ```bash
   /opt/own-tts/dubbing/scripts/deploy.sh
   ```

   ```bash
   cd /opt/own-tts/dubbing && docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.server.yml run --rm seed
   ```

4. Automatic deploy: `.github/workflows/deploy.yml` runs on every push to `main` that changes `dubbing/`. Add two
   repository secrets: `DEPLOY_HOST` (`root@<server ip>`) and `DEPLOY_SSH_KEY` (a private key whose public half is in
   the server's `~/.ssh/authorized_keys`).

With no domain, the page is at `https://<server ip>` with Traefik's self-signed certificate (the browser warns once).
With a domain, set `DUB_HOST` and add `traefik.http.routers.dubbing.tls.certresolver=myresolver` to the web labels.
