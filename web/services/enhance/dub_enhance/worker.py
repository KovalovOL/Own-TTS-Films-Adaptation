"""Enhance service (torch 2.11 "label" environment): restores the TTS voice quality.

enhance: tts/dialogue.wav -> enh/dialogue.wav (48 kHz). settings.enhancer = sidon (default) | none.
Sidon v0.1 (MIT, sarulab-speech): w2v-BERT 2.0 features cleaned and re-synthesized by a vocoder; the authors ship
TorchScript files for CPU and for CUDA, the right pair is picked for the chosen device.
"""
from __future__ import annotations

import numpy as np

from dubcore import audio
from dubcore.hardware import ModelReq
from dubcore.worker import StepContext, Worker

SIDON = ModelReq("sidon", ("cuda", "cpu"), min_free_gb=3,
                 why_not={"mps": "the authors' TorchScript files are traced for CPU and CUDA only"})


class Sidon:
    def __init__(self, device: str):
        import torch
        import transformers
        from huggingface_hub import hf_hub_download

        kind = "cuda" if device.startswith("cuda") else "cpu"
        self.dev = device
        self.fe = torch.jit.load(hf_hub_download("sarulab-speech/sidon-v0.1", f"feature_extractor_{kind}.pt"), map_location=device)
        self.dec = torch.jit.load(hf_hub_download("sarulab-speech/sidon-v0.1", f"decoder_{kind}.pt"), map_location=device)
        self.prep = transformers.SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")

    def restore(self, wav: np.ndarray, sr: int, progress=lambda f: None) -> np.ndarray:
        import torch
        import torchaudio

        with torch.inference_mode():
            peak = float(np.abs(wav).max()) or 1.0
            n_out = int(48000 / sr * len(wav))
            x = torch.tensor(0.9 * wav / peak, dtype=torch.float32).view(1, -1)
            x = torchaudio.functional.highpass_biquad(x, sr, 50)
            x16 = torch.nn.functional.pad(torchaudio.functional.resample(x, sr, 16000), (0, 24000))
            out, cache = [], None
            chunks = x16.view(-1).split(16000 * 20)
            for k, chunk in enumerate(chunks):
                inp = self.prep(torch.nn.functional.pad(chunk, (160, 160)).numpy(), sampling_rate=16000, return_tensors="pt")
                feat = self.fe(inp["input_features"].to(self.dev))["last_hidden_state"]
                if cache is not None:
                    feat = torch.cat([cache, feat], dim=1)
                out.append(self.dec(feat.transpose(1, 2)).view(-1)[:-960].float().cpu())
                cache = feat[:, -1:]
                progress((k + 1) / len(chunks))
            y = torch.cat(out).numpy()[:n_out]
        return audio.fit_length(y, n_out) * peak / 0.9  # keep the input level


def step_enhance(ctx: StepContext) -> str:
    kind = ctx.settings.get("enhancer", "sidon")
    if kind == "none":
        return "skipped (enhancer = none): mix uses tts/dialogue.wav"
    if kind != "sidon":
        raise ValueError(f"unknown enhancer {kind!r} (sidon | none)")
    c = ctx.device(SIDON)
    if ctx.w.sidon is None or ctx.w.sidon.dev != c.device:
        ctx.progress(0.02, f"loading Sidon on {c.device}")
        ctx.w.sidon = Sidon(c.device)
    sr = 24000
    wav = audio.load(ctx.fetch("tts/dialogue.wav"), sr)
    y = ctx.w.sidon.restore(wav, sr, lambda f: ctx.progress(0.05 + 0.9 * f))
    audio.save(ctx.path("enh/dialogue.wav"), y.astype(np.float32), 48000)
    ctx.save("enh/dialogue.wav")
    return f"Sidon on {c.device}"


class EnhanceWorker(Worker):
    service = "enhance"
    steps = {"enhance": step_enhance}
    sidon = None

    def setup(self):
        self.sidon = None

    def expected_kinds(self):
        return ("cuda", "cpu")


def main() -> None:
    EnhanceWorker().run()
