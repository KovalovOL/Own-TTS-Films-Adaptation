# syntax=docker/dockerfile:1
# Layers go from slow-changing to fast-changing: system packages, ML libraries, dubcore, then this service's code
# (a code-only change rebuilds just the last layer). Pip and apt downloads are kept in BuildKit caches.
# Holos weights + stanza resources come from the model registry (engines/holos/<version>/), not the image.
FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean && apt-get update && apt-get install -y --no-install-recommends ffmpeg git
RUN --mount=type=cache,target=/root/.cache/pip pip install torch==2.11.0 torchaudio==2.11.0 --index-url ${TORCH_INDEX}
RUN --mount=type=cache,target=/root/.cache/pip pip install holos-tts==0.4 stanza==1.15.1 librosa==0.11.0 soundfile \
    https://github.com/patriotyk/ipa-uk/archive/3faf05ec50fd4880965b6c76f8e479a4f82117f5.zip \
    https://github.com/patriotyk/ukrainian-word-stress/archive/d5b37ea0abe9711930d9c3b0b13edec5a0675512.zip
COPY dubcore /src/dubcore
RUN --mount=type=cache,target=/root/.cache/pip pip install /src/dubcore
COPY services/tts /src/tts
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps /src/tts
CMD ["python", "-m", "dub_tts"]
