FROM python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.11.0 torchaudio==2.11.0 --index-url ${TORCH_INDEX}
RUN pip install --no-cache-dir "numpy<2" transformers==5.23.0 librosa==0.11.0 silero-vad==6.3 funasr==1.4.29 \
    speechbrain==1.1.1 scikit-learn soundfile
COPY dubcore /src/dubcore
COPY services/analyze /src/analyze
RUN pip install --no-cache-dir /src/dubcore /src/analyze
CMD ["python", "-m", "dub_analyze"]
