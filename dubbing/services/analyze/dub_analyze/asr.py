"""English speech recognition with word timestamps. Factory: settings.asr or DUB_ASR = local | groq.

local: Whisper large-v3-turbo on this machine, through the fastest runtime it has (same model, same words):
       Apple Silicon -> mlx-whisper on the Apple GPU (~8 s per minute of audio on an M4);
       otherwise     -> faster-whisper (CTranslate2): int8 on CPU (~20 s per minute on 3 M4 cores), float16 on CUDA.
       Measured 2026-12-18 on the nold clip against the earlier transformers pipeline (~170 s on CPU):
       the same 107 of 108 words, starts within 0 ms median.
groq:  the same model at Groq (fast, no load here). The clip's dialogue audio leaves the server.
All return [{"s": start, "e": end, "w": word}] in seconds.
"""
from __future__ import annotations

import io
import json
import os
import platform
import urllib.request
import uuid

import numpy as np

from dubcore.hardware import ModelReq, cpu_threads

WHISPER = ModelReq("whisper", ("cuda", "cpu"), min_free_gb=2)
MLX_REPO = os.environ.get("DUB_WHISPER_MLX", "mlx-community/whisper-large-v3-turbo")
CT2_MODEL = os.environ.get("DUB_WHISPER_CT2", "large-v3-turbo")
OPTS = {"language": "en", "word_timestamps": True, "condition_on_previous_text": False}


def _apple() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx_whisper  # noqa: F401
        return True
    except ImportError:
        return False


class LocalWhisper:
    name = "local"

    def __init__(self):
        self.model = None

    def words(self, ctx, v16: np.ndarray) -> list[dict]:
        if _apple():
            import mlx_whisper

            ctx.progress(None, "Whisper large-v3-turbo on the Apple GPU (mlx)")
            o = mlx_whisper.transcribe(v16, path_or_hf_repo=MLX_REPO, temperature=0.0, **OPTS)
            return [{"s": w["start"], "e": w["end"], "w": w["word"]} for s in o["segments"] for w in s.get("words", [])]
        from faster_whisper import WhisperModel

        c = ctx.device(WHISPER)
        if self.model is None:
            cuda = c.kind == "cuda"
            self.model = WhisperModel(CT2_MODEL, device="cuda" if cuda else "cpu",
                                      device_index=int(c.device.split(":")[1]) if cuda and ":" in c.device else 0,
                                      compute_type="float16" if cuda else "int8", cpu_threads=cpu_threads())
        ctx.progress(None, f"Whisper large-v3-turbo on {c.kind} (faster-whisper)")
        segs, _ = self.model.transcribe(v16, beam_size=1, vad_filter=False, **OPTS)
        return [{"s": w.start, "e": w.end, "w": w.word} for s in segs for w in s.words]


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
