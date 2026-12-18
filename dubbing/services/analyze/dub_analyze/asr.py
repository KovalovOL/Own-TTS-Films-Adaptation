"""English speech recognition with word timestamps. Factory: settings.asr or DUB_ASR = local | groq.

local: Whisper large-v3-turbo through transformers on this machine. Word timestamps hang on MPS, so CUDA or CPU.
groq:  the same model at Groq (fast, no GPU needed). The clip's dialogue audio leaves the server.
Both return [{"s": start, "e": end, "w": word}] in seconds.
"""
from __future__ import annotations

import io
import json
import os
import urllib.request
import uuid

import numpy as np

from dubcore.hardware import ModelReq

WHISPER = ModelReq("whisper", ("cuda", "cpu"), min_free_gb=3,
                   why_not={"mps": "word timestamps hang on MPS (measured on this project)"})
MODEL_ID = os.environ.get("DUB_WHISPER_MODEL", "openai/whisper-large-v3-turbo")


class LocalWhisper:
    name = "local"

    def __init__(self):
        self.pipe = None

    def words(self, ctx, v16: np.ndarray) -> list[dict]:
        import torch
        from transformers import pipeline

        c = ctx.device(WHISPER)
        if self.pipe is None:
            dtype = torch.float16 if c.kind == "cuda" else torch.float32
            self.pipe = pipeline("automatic-speech-recognition", model=MODEL_ID, dtype=dtype, device=c.device)
        out = self.pipe(v16.copy(), return_timestamps="word", chunk_length_s=30,
                        generate_kwargs={"language": "en", "task": "transcribe"})
        return [{"s": w["timestamp"][0], "e": w["timestamp"][1] or w["timestamp"][0] + 0.3, "w": w["text"]}
                for w in out["chunks"]]


class GroqWhisper:
    name = "groq"
    url = "https://api.groq.com/openai/v1/audio/transcriptions"

    def words(self, ctx, v16: np.ndarray) -> list[dict]:
        import soundfile as sf

        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("DUB_ASR=groq needs GROQ_API_KEY")
        buf = io.BytesIO()
        sf.write(buf, v16, 16000, format="FLAC")
        b = uuid.uuid4().hex
        fields = {"model": "whisper-large-v3-turbo", "language": "en", "response_format": "verbose_json",
                  "timestamp_granularities[]": "word", "temperature": "0"}
        body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
        body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="dialogue.flac"\r\nContent-Type: audio/flac\r\n\r\n'.encode()
        body += buf.getvalue() + f"\r\n--{b}--\r\n".encode()
        req = urllib.request.Request(self.url, body, {"Authorization": f"Bearer {key}", "User-Agent": "dub-analyze/0.1",
                                                      "Content-Type": f"multipart/form-data; boundary={b}"})
        ctx.progress(None, "ASR at Groq (whisper-large-v3-turbo)")
        res = json.load(urllib.request.urlopen(req, timeout=300))
        return [{"s": w["start"], "e": w["end"], "w": " " + w["word"].strip()} for w in res.get("words", [])]


_ASR = {"local": LocalWhisper, "groq": GroqWhisper}
_cache: dict[str, object] = {}


def get(name: str | None):
    name = name or os.environ.get("DUB_ASR", "local")
    if name not in _ASR:
        raise ValueError(f"unknown ASR backend {name!r}; known: {', '.join(_ASR)}")
    if name not in _cache:
        _cache[name] = _ASR[name]()
    return _cache[name]
