# Demucs + DeepFilterNet pin torch 2.2; Bandit v2 runs on it too.
# TORCH_INDEX: https://download.pytorch.org/whl/cpu (default) or .../whl/cu121 for NVIDIA.
FROM python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG BANDIT_COMMIT=d5563d9031e95fdaa3e5a73d5020b9a0df61adb6
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.2.2 torchaudio==2.2.2 --index-url ${TORCH_INDEX}
RUN pip install --no-cache-dir "numpy<2" demucs==4.1.0 deepfilternet==0.5.6 librosa==0.10.2.post1 soundfile
# Bandit v2 code (Apache-2.0) at a pinned commit; weights come from the model registry (CC BY-SA 4.0)
RUN git clone https://github.com/kwatcharasupat/bandit-v2 /opt/bandit-v2 && git -C /opt/bandit-v2 checkout ${BANDIT_COMMIT} \
    && rm -rf /opt/bandit-v2/.git
COPY dubcore /src/dubcore
COPY services/separate /src/separate
RUN pip install --no-cache-dir /src/dubcore /src/separate
ENV DUB_BANDIT_SRC=/opt/bandit-v2
CMD ["python", "-m", "dub_separate"]
