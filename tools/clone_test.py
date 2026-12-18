"""Clone the actor's voice from dataset segments with Holos: one reference per recording style.

  .runtime/holos/bin/python -I tools/clone_test.py
"""
import json, os, re, unicodedata, importlib.util
from pathlib import Path
P = Path(__file__).resolve().parents[1]; MD = P / ".runtime/models/holos"
OUT = P / "samples/03-stupka-first-test"; REF = OUT / "references"
os.environ["STANZA_RESOURCES_DIR"] = str(MD / "stanza"); os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, soundfile as sf, torch
spec = importlib.util.spec_from_file_location("tn", P / ".mimvox-source/engine/src/mimvox_engine/backends/omnivoice_text.py")
tn = importlib.util.module_from_spec(spec); spec.loader.exec_module(tn)
from holos.models import HolosTTS, VoiceEncoder
from ipa_uk import ipa
from ukrainian_word_stress import Stressifier

STYLES = {  # style name -> source recordings
    "declamatory-psalm": ["9bvcmTwCqG8"],
    "intimate-kryla": ["gkGBkByLVKE", "kkHMxXsnE5k", "msqAn4OiZlA", "i4sSVshrb7c"],
    "lyrical-prevert": ["A5_Fd_vHlWc"],
    "speech-with-music": ["2ZfQwEjqK2c"],
}
rows = [json.loads(l) for l in open(P / "data/actor/metadata.jsonl")]
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
model = HolosTTS(MD / "holos.pt", device="cpu", voices_path=MD / "voices.pt"); enc = VoiceEncoder(MD / "voice_encoder.pt", device="cpu")
stress = Stressifier()
def phon(t):
    t = unicodedata.normalize("NFC", t); t = tn._uk(t); t = re.sub(r"\s+", " ", t).strip(); return ipa(stress(t))

text = (P / "texts/test-uk.txt").read_text(encoding="utf-8").strip()
pieces = [p for p in re.split(r"(?<=[.!?])\s+", text) if p]
gap = np.zeros(int(0.15 * 24000), np.float32)
for style, sources in STYLES.items():
    segs = sorted([r for r in rows if r["usable"] and r["source"] in sources], key=lambda r: -r["speaker_sim"])
    clip, used = [], []
    for r in segs:
        a, _ = sf.read(P / f"data/actor/segments/{r['id']}.wav", dtype="float32")
        clip += [a, np.zeros(int(0.3 * 24000), np.float32)]; used.append(r["id"])
        if sum(len(c) for c in clip) > 20 * 24000: break
    ref = REF / f"{style}.wav"; sf.write(ref, np.concatenate(clip), 24000)
    with torch.inference_mode():
        voice = enc.encode(str(ref)); out = []
        for p in pieces:
            w = model.generate(phon(p), voice).squeeze().float().numpy(); out += [w, gap]
    a = np.concatenate(out); a *= 0.9 / np.abs(a).max()
    sf.write(OUT / f"{style}.wav", a, 24000)
    print(style, "ref", round(sum(len(c) for c in clip) / 24000, 1), "s from", used, flush=True)
