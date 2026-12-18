"""Speech restoration with Sidon v0.1 (label env): re-synthesizes speech from cleaned w2v-BERT 2.0 features with a
vocoder, like Google's Miipher / Adobe Enhance. MIT, multilingual. https://huggingface.co/sarulab-speech/sidon-v0.1

  tools/heavy.sh .runtime/label/bin/python -I tools/restore_sidon.py a.wav [b.wav ...]   ->  <dir>/sidon/<name>.wav (48 kHz)

Port of the authors' demo (sarulab-speech/sidon_demo_beta) to CPU/MPS.
"""
import os, sys
from pathlib import Path

import numpy as np, soundfile as sf, torch, torchaudio, transformers
from huggingface_hub import hf_hub_download

torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
DEV = "cpu"
fe = torch.jit.load(hf_hub_download("sarulab-speech/sidon-v0.1", "feature_extractor_cpu.pt"), map_location=DEV)
decoder = torch.jit.load(hf_hub_download("sarulab-speech/sidon-v0.1", "decoder_cpu.pt"), map_location=DEV)
prep = transformers.SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")


@torch.inference_mode()
def restore(wav, sr):
    peak = float(np.abs(wav).max()) or 1.0
    n_out = int(48000 / sr * len(wav))
    x = torch.tensor(0.9 * wav / peak, dtype=torch.float32).view(1, -1)
    x = torchaudio.functional.highpass_biquad(x, sr, 50)
    x16 = torch.nn.functional.pad(torchaudio.functional.resample(x, sr, 16000), (0, 24000))
    out, cache = [], None
    for chunk in x16.view(-1).split(16000 * 96):
        inp = prep(torch.nn.functional.pad(chunk, (160, 160)).numpy(), sampling_rate=16000, return_tensors="pt")
        feat = fe(inp["input_features"].to(DEV))["last_hidden_state"]
        if cache is not None:
            feat = torch.cat([cache, feat], dim=1)
        out.append(decoder(feat.transpose(1, 2)).view(-1)[:-960])
        cache = feat[:, -1:]
    y = torch.cat(out).numpy()[:n_out]
    return np.pad(y, (0, max(0, n_out - len(y)))) * peak / 0.9  # keep the input level


for f in map(Path, sys.argv[1:]):
    wav, sr = sf.read(f, dtype="float32")
    wav = wav.mean(1) if wav.ndim > 1 else wav
    dst = f.parent / "sidon" / f.name; dst.parent.mkdir(exist_ok=True)
    sf.write(dst, restore(wav, sr), 48000); print(dst, flush=True)
