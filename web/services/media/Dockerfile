# syntax=docker/dockerfile:1
# Layers go from slow-changing to fast-changing: system packages, ML libraries, dubcore, then this service's code
# (a code-only change rebuilds just the last layer). Pip and apt downloads are kept in BuildKit caches.
FROM python:3.12-slim
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean && apt-get update && apt-get install -y --no-install-recommends ffmpeg
RUN --mount=type=cache,target=/root/.cache/pip pip install numpy soundfile
COPY dubcore /src/dubcore
RUN --mount=type=cache,target=/root/.cache/pip pip install /src/dubcore
COPY services/media /src/media
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps /src/media
CMD ["python", "-m", "dub_media"]
