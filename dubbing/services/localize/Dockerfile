# syntax=docker/dockerfile:1
# Layers go from slow-changing to fast-changing: system packages, ML libraries, dubcore, then this service's code
# (a code-only change rebuilds just the last layer). Pip and apt downloads are kept in BuildKit caches.
# No ML libraries: the model runs at the provider (see dub_localize/ai/profiles.toml).
FROM python:3.12-slim
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY dubcore /src/dubcore
RUN --mount=type=cache,target=/root/.cache/pip pip install /src/dubcore
COPY services/localize /src/localize
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps /src/localize
CMD ["python", "-m", "dub_localize"]
