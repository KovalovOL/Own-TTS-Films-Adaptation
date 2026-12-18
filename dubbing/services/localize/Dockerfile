# No ML libraries: the model runs at the provider (see dub_localize/ai/profiles.toml).
FROM python:3.12-slim
COPY dubcore /src/dubcore
COPY services/localize /src/localize
RUN pip install --no-cache-dir /src/dubcore /src/localize
CMD ["python", "-m", "dub_localize"]
