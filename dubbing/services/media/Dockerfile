FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY dubcore /src/dubcore
COPY services/media /src/media
RUN pip install --no-cache-dir /src/dubcore /src/media numpy soundfile
CMD ["python", "-m", "dub_media"]
