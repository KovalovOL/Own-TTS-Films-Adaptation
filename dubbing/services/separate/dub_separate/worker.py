"""Separation service (torch 2.2 environment: Demucs, DeepFilterNet3, Bandit v2).

separate: media/audio.wav -> sep/vocals.wav + sep/no_vocals.wav (Demucs htdemucs, stereo 44.1 kHz)
          and sep/bandit/{speech,music,sfx}.wav (Bandit v2, film-trained, mono 48 kHz)
bed:      the background under the dub, bed/background.wav (stereo 48 kHz). Bandit music+sfx, except phrases
          where Bandit's background is not >= 10 dB below its speech (screams/whispers leak there): those get
          Demucs no_vocals + DeepFilterNet residual between phrases + room-tone fill under the phrase.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

from dubcore import audio
from dubcore.hardware import ModelReq
from dubcore.worker import StepContext, Worker

DEMUCS = ModelReq("demucs", ("cuda", "mps", "cpu"), min_free_gb=2)
BANDIT = ModelReq("bandit", ("cuda", "cpu"), min_free_gb=2,
                  why_not={"mps": "not validated on MPS (complex STFT masks); CPU takes ~1 min per minute of audio"})
DFN = ModelReq("deepfilternet", ("cuda", "cpu"), min_free_gb=1, why_not={"mps": "DeepFilterNet has no MPS support"})
BANDIT_FS, CHUNK, HOP = 48000, 8.0, 4.0
SR = 48000


class Models:
    """Loaded once per worker, on the device chosen for each."""
    def __init__(self, w: "SeparateWorker"):
        self.w = w
        self._demucs = self._bandit = self._dfn = None

    def demucs(self, ctx):
        dev = ctx.device(DEMUCS).device
        if self._demucs is None:
            from demucs.pretrained import get_model
            self._demucs = get_model("htdemucs").eval()
        return self._demucs, dev

    def bandit(self, ctx):
        dev = ctx.device(BANDIT).device
        if self._bandit is None:
            import torch
            from torch import nn
            src = os.environ.get("DUB_BANDIT_SRC", "/opt/bandit-v2")
            sys.path.insert(0, src)
            sys.modules.setdefault("pytorch_lightning", types.SimpleNamespace(LightningModule=nn.Module))
            from src.models.bandit.bandit import Bandit  # noqa: E402  (kwatcharasupat/bandit-v2, Apache-2.0)

            m = Bandit(in_channels=1, stems=["speech", "music", "sfx"], band_type="musical", n_bands=64,
                       normalize_channel_independently=False, treat_channel_as_feature=True, n_sqm_modules=8,
                       emb_dim=128, rnn_dim=256, bidirectional=True, rnn_type="GRU", mlp_dim=512,
                       hidden_activation="Tanh", complex_mask=True, use_freq_weights=True, n_fft=2048,
                       win_length=2048, hop_length=512, window_fn="hann_window", normalized=True, pad_mode="reflect",
                       onesided=True, fs=BANDIT_FS)
            ver = os.environ.get("DUB_BANDIT_VERSION", "checkpoint-multi")
            ckpt_path = self.w.models.engine("bandit-v2", ver) / "checkpoint-multi.ckpt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)  # weights only: no code from the file
            sd = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
            missing, _ = m.load_state_dict(sd, strict=False)
            if missing:
                raise RuntimeError(f"Bandit checkpoint is missing weights: {missing[:5]}")
            self._bandit = m.eval().to(dev)
        return self._bandit, dev

    def dfn(self, ctx):
        dev = ctx.device(DFN).device
        if self._dfn is None:
            if dev == "cpu":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""  # DeepFilterNet picks CUDA by itself when it sees one
            from df.enhance import init_df
            self._dfn = init_df()
        return self._dfn


def step_separate(ctx: StepContext) -> str:
    import torch
    from demucs.apply import apply_model

    src = ctx.fetch("media/audio.wav")
    model, dev = ctx.w.m.demucs(ctx)
    ctx.progress(0.05, f"Demucs htdemucs on {dev}")
    wav = torch.from_numpy(audio.load(src, model.samplerate, 2))
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.inference_mode():
        est = apply_model(model, ((wav - mu) / sd)[None], device=dev, shifts=1, split=True, overlap=0.25,
                          progress=False)[0] * sd + mu
    vi = model.sources.index("vocals")
    vocals = est[vi].cpu().numpy()
    rest = (est.sum(0) - est[vi]).cpu().numpy()
    audio.save(ctx.path("sep/vocals.wav"), vocals, model.samplerate)
    audio.save(ctx.path("sep/no_vocals.wav"), rest, model.samplerate)
    ctx.save("sep/vocals.wav"); ctx.save("sep/no_vocals.wav")

    if ctx.settings.get("bed_mode", "hybrid") == "room":  # the bed will not use Bandit: skip the slowest model
        return f"Demucs on {dev}; Bandit skipped (background: Demucs + room tone)"
    return f"Demucs on {dev}, Bandit on {run_bandit(ctx, src)}"


def run_bandit(ctx: StepContext, src) -> str:
    """Bandit v2 stems sep/bandit/{speech,music,sfx}.wav; returns the device."""
    import torch

    bandit, bdev = ctx.w.m.bandit(ctx)
    ctx.progress(0.35, f"Bandit v2 on {bdev}")
    x = audio.load(src, BANDIT_FS)
    n, c, h = len(x), int(CHUNK * BANDIT_FS), int(HOP * BANDIT_FS)
    pad = np.pad(x, (c, c + h))
    win = np.hanning(c).astype(np.float32) + 1e-4
    acc = {s: np.zeros(len(pad), np.float32) for s in bandit.stems}
    norm = np.zeros(len(pad), np.float32)
    starts = list(range(h, len(pad) - c + 1, h))  # the chunk at 0 is all padding, outside the kept part
    with torch.inference_mode():
        for k, s in enumerate(starts):
            seg = torch.from_numpy(pad[s:s + c])[None, None].to(bdev)
            out = bandit({"mixture": {"audio": seg}})["estimates"]
            for st in acc:
                acc[st][s:s + c] += out[st]["audio"][0, 0].float().cpu().numpy() * win
            norm[s:s + c] += win
            ctx.progress(0.35 + 0.6 * (k + 1) / len(starts))
    for st in acc:
        audio.save(ctx.path(f"sep/bandit/{st}.wav"), (acc[st] / np.maximum(norm, 1e-3))[c:c + n], BANDIT_FS)
        ctx.save(f"sep/bandit/{st}.wav")
    return bdev


def step_bed(ctx: StepContext) -> str:
    import torch
    from df.enhance import enhance

    lines = ctx.load_json("analysis/lines.json")["lines"]
    model, state, _ = ctx.w.m.dfn(ctx)
    fs = state.sr()  # 48 kHz
    v = audio.load(ctx.fetch("sep/vocals.wav"), fs)
    ctx.progress(0.1, "DeepFilterNet: speech vs room tone in the vocal stem")
    with torch.inference_mode():
        speech = enhance(model, state, torch.from_numpy(v)[None], pad=True)[0].numpy()[:len(v)]
    import librosa  # STFT for the room-tone spectrum

    res = v - speech
    if fs != SR:
        res = librosa.resample(res, orig_sr=fs, target_sr=SR)
    bed = audio.load(ctx.fetch("sep/no_vocals.wav"), SR, 2)
    n = bed.shape[1]
    res = audio.fit_length(res, n)

    inside = np.zeros(n, np.float32)
    for l in lines:
        inside[int(l["start"] * SR):int(l["end"] * SR)] = 1
    f = int(0.05 * SR)
    inside = np.convolve(inside, np.ones(f) / f, mode="same")  # 50 ms fades
    S = librosa.stft(res, n_fft=2048, hop_length=512)
    out_frames = inside[::512][:S.shape[1]] < 0.01
    mag = np.abs(S[:, out_frames]) if out_frames.any() else np.abs(S)
    quiet = mag.sum(0) <= np.median(mag.sum(0))
    tone_mag = mag[:, quiet].mean(1, keepdims=True)
    rng = np.random.default_rng(0)
    tone = librosa.istft(tone_mag * np.exp(2j * np.pi * rng.random((S.shape[0], S.shape[1]))), hop_length=512, length=n)
    room = bed + (res * (1 - inside) + tone * inside)[None]
    mode = ctx.settings.get("bed_mode", "hybrid")
    if mode == "room":        # Demucs background + room tone everywhere (separate did not run Bandit)
        audio.save(ctx.path("bed/background.wav"), room.astype(np.float32), SR)
        ctx.save("bed/background.wav")
        ctx.save_json("bed/report.json", {"room_tone_lines": [l["id"] for l in lines], "bandit_lines": 0})
        return f"room bed; room tone under {len(lines)} of {len(lines)} phrases"
    try:
        ctx.fetch("sep/bandit/music.wav")
    except Exception:  # separate skipped Bandit (bed_mode was "room" then): run it now
        ctx.progress(0.5, "Bandit v2 (skipped by separate)")
        run_bandit(ctx, ctx.fetch("media/audio.wav"))
    ctx.progress(0.6, "choosing Bandit or room tone per phrase")

    bb = audio.fit_length(audio.load(ctx.fetch("sep/bandit/music.wav"), SR) + audio.load(ctx.fetch("sep/bandit/sfx.wav"), SR), n)
    bs = audio.fit_length(audio.load(ctx.fetch("sep/bandit/speech.wav"), SR), n)
    leaky = np.zeros(n, np.float32)
    flagged = []
    for l in lines:
        a, b = int(l["start"] * SR), int(l["end"] * SR)
        if audio.db(bb[a:b]) - audio.db(bs[a:b]) > -10:
            leaky[a:b] = 1
            flagged.append(l["id"])
    if mode == "bandit":      # Bandit's music + effects everywhere
        leaky[:], flagged = 0, []
    leaky = np.convolve(leaky, np.ones(f) / f, mode="same")
    background = room * leaky[None] + np.repeat(bb[None], 2, 0) * (1 - leaky)[None]
    audio.save(ctx.path("bed/background.wav"), background.astype(np.float32), SR)
    ctx.save("bed/background.wav")
    ctx.save_json("bed/report.json", {"room_tone_lines": flagged, "bandit_lines": len(lines) - len(flagged)})
    return f"{mode} bed; room tone under {len(flagged)} of {len(lines)} phrases"


class SeparateWorker(Worker):
    service = "separate"
    steps = {"separate": step_separate, "bed": step_bed}

    def setup(self):
        self.m = Models(self)


def main() -> None:
    SeparateWorker().run()
