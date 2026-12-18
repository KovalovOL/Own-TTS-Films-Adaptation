"""Audio I/O through ffmpeg (any format, any rate, no librosa needed) and small signal helpers. Needs numpy."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .worker import ffmpeg_bin


def load(path: Path, sr: int, channels: int = 1) -> np.ndarray:
    """float32 array: (n,) for mono, (channels, n) otherwise."""
    out = subprocess.run([ffmpeg_bin(), "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le",
                          "-ac", str(channels), "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(out, np.float32).copy()
    return a if channels == 1 else a.reshape(-1, channels).T


def save(path: Path, a: np.ndarray, sr: int) -> Path:
    import soundfile as sf

    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, a.T if a.ndim > 1 else a, sr, subtype="FLOAT")
    return path


def run_ffmpeg(*args) -> None:
    subprocess.run([ffmpeg_bin(), "-nostdin", "-hide_banner", "-v", "error", "-y", *map(str, args)], check=True)


def probe(path: Path) -> dict:
    ffprobe = str(Path(ffmpeg_bin()).with_name("ffprobe")) if "/" in ffmpeg_bin() else "ffprobe"
    try:
        out = subprocess.run([ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                             capture_output=True, check=True, text=True).stdout
        return json.loads(out)
    except (FileNotFoundError, subprocess.CalledProcessError):
        # no ffprobe next to ffmpeg (e.g. a static ffmpeg build): duration from the decoded audio
        a = load(path, 8000)
        return {"format": {"duration": str(len(a) / 8000)}, "streams": []}


def fit_length(a: np.ndarray, n: int) -> np.ndarray:
    if a.shape[-1] >= n:
        return a[..., :n]
    pad = [(0, 0)] * (a.ndim - 1) + [(0, n - a.shape[-1])]
    return np.pad(a, pad)


def rms(a: np.ndarray, floor: float = 0.0) -> float:
    x = a[np.abs(a) > floor] if floor else a
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 1e-9


def db(a: np.ndarray) -> float:
    return 20 * np.log10(rms(a) + 1e-9)
