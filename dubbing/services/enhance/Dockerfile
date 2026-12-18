# Sidon TorchScript (cpu or cuda pair) and w2v-BERT 2.0 preprocessor download into the HF cache volume on first use.
FROM python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.11.0 torchaudio==2.11.0 --index-url ${TORCH_INDEX}
RUN pip install --no-cache-dir "numpy<2" transformers==5.23.0 huggingface-hub soundfile
COPY dubcore /src/dubcore
COPY services/enhance /src/enhance
RUN pip install --no-cache-dir /src/dubcore /src/enhance
CMD ["python", "-m", "dub_enhance"]
