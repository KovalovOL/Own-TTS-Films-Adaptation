# Holos weights + stanza resources come from the model registry (engines/holos/<version>/), not the image.
FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.11.0 torchaudio==2.11.0 --index-url ${TORCH_INDEX}
RUN pip install --no-cache-dir holos-tts==0.4 stanza==1.15.1 librosa==0.11.0 soundfile \
    https://github.com/patriotyk/ipa-uk/archive/3faf05ec50fd4880965b6c76f8e479a4f82117f5.zip \
    https://github.com/patriotyk/ukrainian-word-stress/archive/d5b37ea0abe9711930d9c3b0b13edec5a0675512.zip
COPY dubcore /src/dubcore
COPY services/tts /src/tts
RUN pip install --no-cache-dir /src/dubcore /src/tts
CMD ["python", "-m", "dub_tts"]
