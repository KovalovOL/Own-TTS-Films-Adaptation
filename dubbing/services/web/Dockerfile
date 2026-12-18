FROM python:3.12-slim
WORKDIR /app
COPY dubcore /src/dubcore
COPY services/web /src/api
RUN pip install --no-cache-dir /src/dubcore /src/api fastapi==0.124.* "uvicorn[standard]" python-multipart
EXPOSE 8000
CMD ["python", "-m", "dub_web"]
