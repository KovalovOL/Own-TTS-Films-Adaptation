"""Cinematic separation into speech / music / sfx with Bandit v2 (label env).

  tools/heavy.sh .runtime/label/bin/python -I tools/separate_cinematic.py data/film/nold/clip.wav data/film/nold/sep/bandit

Model: kwatcharasupat/bandit-v2 (code Apache-2.0, cloned to .runtime/src/bandit-v2), weights
"checkpoint-multi" (multilingual DnR v3, CC BY-SA 4.0, zenodo.org/records/12701995) in .runtime/models/bandit-v2.
Unlike Demucs (music model: "vocals" takes every voice-like sound and room tone), it is trained on film mixes:
dialogue vs music vs effects/ambience. Writes speech.wav, music.wav, sfx.wav, background.wav (music + sfx), 48 kHz.
"""
import os, sys, types
from pathlib import Path

import numpy as np, soundfile as sf, librosa, torch
from torch import nn

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / ".runtime/src/bandit-v2"))
sys.modules["pytorch_lightning"] = types.SimpleNamespace(LightningModule=nn.Module)  # only the base class is used
from src.models.bandit.bandit import Bandit  # noqa: E402

FS, CHUNK, HOP = 48000, 8.0, 4.0
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
model = Bandit(in_channels=1, stems=["speech", "music", "sfx"], band_type="musical", n_bands=64,
               normalize_channel_independently=False, treat_channel_as_feature=True, n_sqm_modules=8, emb_dim=128,
               rnn_dim=256, bidirectional=True, rnn_type="GRU", mlp_dim=512, hidden_activation="Tanh",
               complex_mask=True, use_freq_weights=True, n_fft=2048, win_length=2048, hop_length=512,
               window_fn="hann_window", normalized=True, pad_mode="reflect", onesided=True, fs=FS)
ckpt = torch.load(P / ".runtime/models/bandit-v2/checkpoint-multi.ckpt", map_location="cpu", weights_only=True)
sd = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not missing, f"missing weights: {missing[:5]}"
model.eval()

x, _ = librosa.load(src, sr=FS, mono=True)
n, c, h = len(x), int(CHUNK * FS), int(HOP * FS)
pad = np.pad(x, (c, c + h))
win = np.hanning(c).astype(np.float32) + 1e-4
acc = {s: np.zeros(len(pad), np.float32) for s in model.stems}; norm = np.zeros(len(pad), np.float32)
with torch.inference_mode():
    for s in range(0, len(pad) - c + 1, h):
        seg = torch.from_numpy(pad[s:s + c])[None, None]
        est = model({"mixture": {"audio": seg}})["estimates"]
        for k in acc:
            acc[k][s:s + c] += est[k]["audio"][0, 0].float().numpy() * win
        norm[s:s + c] += win
for k in acc:
    acc[k] = (acc[k] / np.maximum(norm, 1e-3))[c:c + n]
    sf.write(out / f"{k}.wav", acc[k], FS)
sf.write(out / "background.wav", acc["music"] + acc["sfx"], FS)
print("wrote", ", ".join(f"{k}.wav" for k in acc), "background.wav to", out)
