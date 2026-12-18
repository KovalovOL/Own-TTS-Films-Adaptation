"""Emotion library from an actor's own labeled phrases: one Holos reference per emotion, then speak with it.

  .runtime/holos/bin/python -I tools/emotion_library_test.py data/vitovska samples/04-vitovska-emotion-library

For each emotion label in <data>/metadata.jsonl (emotion2vec+), the usable phrases of the target speaker with that
label are ranked by label confidence x speaker similarity, and the best are joined into a ~15 s reference.
Output: references/<emotion>.wav, test-text.wav (neutral reference), <nn>-<emotion>-{shared,own}.wav, ALL-*.wav,
library.json (which phrases went into each reference).
"""
import json, os, re, sys, unicodedata, importlib.util
from pathlib import Path
P = Path(__file__).resolve().parents[1]; MD = P / ".runtime/models/holos"
DATA = P / (sys.argv[1] if len(sys.argv) > 1 else "data/vitovska")
OUT = P / (sys.argv[2] if len(sys.argv) > 2 else "samples/04-vitovska-emotion-library"); REF = OUT / "references"
REF.mkdir(parents=True, exist_ok=True)
os.environ["STANZA_RESOURCES_DIR"] = str(MD / "stanza"); os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, soundfile as sf, torch
spec = importlib.util.spec_from_file_location("tn", P / ".mimvox-source/engine/src/mimvox_engine/backends/omnivoice_text.py")
tn = importlib.util.module_from_spec(spec); spec.loader.exec_module(tn)
from holos.models import HolosTTS, VoiceEncoder
from ipa_uk import ipa
from ukrainian_word_stress import Stressifier

EMOTIONS = ["neutral", "happy", "sad", "angry", "surprised", "fearful", "disgusted"]
REF_S, MIN_REF_S, SR = 15.0, 6.0, 24000
lines = json.loads((P / "texts/emotion-lines.json").read_text(encoding="utf-8"))
rows = [json.loads(l) for l in open(DATA / "metadata.jsonl")]
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
model = HolosTTS(MD / "holos.pt", device="cpu", voices_path=MD / "voices.pt"); enc = VoiceEncoder(MD / "voice_encoder.pt", device="cpu")
stress = Stressifier()


def phon(t):
    t = unicodedata.normalize("NFC", t); t = tn._uk(t); t = re.sub(r"\s+", " ", t).strip(); return ipa(stress(t))


def speak(text, voice):
    gap = np.zeros(int(0.15 * SR), np.float32); out = []
    for p in [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p]:
        with torch.inference_mode():
            out += [model.generate(phon(p), voice).squeeze().float().numpy(), gap]
    a = np.concatenate(out); return a * 0.9 / np.abs(a).max()


library, voices = {}, {}
for emo in EMOTIONS:
    cand = [r for r in rows if r["usable"] and r.get("emotion") == emo]
    cand.sort(key=lambda r: -r["emotion_scores"][emo] * r["speaker_sim"])
    clip, used = [], []
    for r in cand:
        a, _ = sf.read(DATA / "segments" / f"{r['id']}.wav", dtype="float32")
        clip += [a, np.zeros(int(0.3 * SR), np.float32)]; used.append(r["id"])
        if sum(len(c) for c in clip) >= REF_S * SR:
            break
    dur = sum(len(c) for c in clip) / SR
    if dur < MIN_REF_S:
        print(f"{emo}: only {dur:.1f} s of material, skipped", flush=True); continue
    sf.write(REF / f"{emo}.wav", np.concatenate(clip), SR)
    with torch.inference_mode():
        voices[emo] = enc.encode(str(REF / f"{emo}.wav"))
    library[emo] = dict(reference_s=round(dur, 1), phrases=used, available=len(cand))
    print(f"{emo}: reference {dur:.1f} s from {len(used)} of {len(cand)} phrases", flush=True)

sf.write(OUT / "test-text.wav", speak((P / "texts/test-uk.txt").read_text(encoding="utf-8"), voices["neutral"]), SR)
gap = np.zeros(int(0.8 * SR), np.float32); all_shared, all_own = [], []
for i, emo in enumerate(voices, 1):
    a, o = speak(lines["shared"], voices[emo]), speak(lines["own"][emo], voices[emo])
    sf.write(OUT / f"{i:02}-{emo}-shared.wav", a, SR); sf.write(OUT / f"{i:02}-{emo}-own.wav", o, SR)
    all_shared += [a, gap]; all_own += [o, gap]
sf.write(OUT / "ALL-shared-line.wav", np.concatenate(all_shared), SR)
sf.write(OUT / "ALL-own-lines.wav", np.concatenate(all_own), SR)
json.dump(dict(order=list(voices), library=library), open(OUT / "library.json", "w"), indent=1)
