# syntax=docker/dockerfile:1
# Layers go from slow-changing to fast-changing: system packages, ML libraries, dubcore, then this service's code
# (a code-only change rebuilds just the last layer). Pip and apt downloads are kept in BuildKit caches.
# Demucs + DeepFilterNet pin torch 2.2; Bandit v2 runs on it too.
# TORCH_INDEX: https://download.pytorch.org/whl/cpu (default) or .../whl/cu121 for NVIDIA.
FROM python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG BANDIT_COMMIT=d5563d9031e95fdaa3e5a73d5020b9a0df61adb6
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean && apt-get update && apt-get install -y --no-install-recommends ffmpeg git
RUN --mount=type=cache,target=/root/.cache/pip pip install torch==2.2.2 torchaudio==2.2.2 --index-url ${TORCH_INDEX}
RUN --mount=type=cache,target=/root/.cache/pip pip install "numpy<2" demucs==4.1.0 deepfilternet==0.5.6 librosa==0.10.2.post1 soundfile
# Bandit v2 code (Apache-2.0) at a pinned commit; weights come from the model registry (CC BY-SA 4.0)
RUN git clone https://github.com/kwatcharasupat/bandit-v2 /opt/bandit-v2 && git -C /opt/bandit-v2 checkout ${BANDIT_COMMIT} \
    && rm -rf /opt/bandit-v2/.git
ENV DUB_BANDIT_SRC=/opt/bandit-v2
COPY dubcore /src/dubcore
RUN --mount=type=cache,target=/root/.cache/pip pip install /src/dubcore
COPY services/separate /src/separate
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-deps /src/separate
CMD ["python", "-m", "dub_separate"]
