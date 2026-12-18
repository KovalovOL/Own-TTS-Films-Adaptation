# syntax=docker/dockerfile:1
# Layers go from slow-changing to fast-changing: system packages, ML libraries, dubcore, then this service's code
# (a code-only change rebuilds just the last layer). Pip and apt downloads are kept in BuildKit caches.
# Sidon TorchScript (cpu or cuda pair) and w2v-BERT 2.0 preprocessor download into the HF cache volume on first use.
FROM python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean && apt-get update && apt-get install -y --no-install-recommends ffmpeg
RUN --mount=type=cache,target=/root/.cache/pip pip install torch==2.11.0 torchaudio==2.11.0 --index-url ${TORCH_INDEX}
RUN --mount=type=cache,target=/root/.cache/pip pip install "numpy<2" transformers==5.23.0 huggingface-hub soundfile
COPY dubcore /src/dubcore
RUN --mount=type=cache,target=/root/.cache/pip pip install /src/dubcore
COPY services/enhance /src/enhance
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps /src/enhance
CMD ["python", "-m", "dub_enhance"]
