# syntax=docker/dockerfile:1
# Layers go from slow-changing to fast-changing: system packages, ML libraries, dubcore, then this service's code
# (a code-only change rebuilds just the last layer). Pip and apt downloads are kept in BuildKit caches.
FROM python:3.12-slim
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/pip pip install fastapi==0.124.* "uvicorn[standard]" python-multipart
COPY dubcore /src/dubcore
RUN --mount=type=cache,target=/root/.cache/pip pip install /src/dubcore
COPY services/web /src/web
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps /src/web
EXPOSE 8000
COPY scripts /src/scripts
CMD ["python", "-m", "dub_web"]
