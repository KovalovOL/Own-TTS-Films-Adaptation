"""Dub an analyzed film clip with Holos (holos env).

  .runtime/holos/bin/python -I tools/film_dub.py data/film/nold [directed,auto]

Voices come from voices.json: dub-uk.json maps each speaker to a registry name.

Reads <dir>/dub-uk.json (one Ukrainian line per original phrase id, with speaker and a 'directed' emotion) and
<dir>/lines.json (film_analyze.py: exact phrase start/end, emotion and arousal of the English original).
Each line is voiced to last exactly as long as the original phrase (Holos speed 0.75-1.5, then a small
time-stretch), placed at its start and matched to its loudness. Phrases without a dub line keep the original sound.
Writes <dir>/dub/dialogue-directed.wav (localizer's emotion tags), dialogue-auto.wav (emotion from the English
audio) and report-*.json (warn = translation too long/short for the phrase: rewrite it). Then: film_mix.py.
"""
import json, os, re, sys, unicodedata, importlib.util
from pathlib import Path
P = Path(__file__).resolve().parents[1]; MD = P / ".runtime/models/holos"
DIR = P / sys.argv[1]; OUT = DIR / "dub"; OUT.mkdir(exist_ok=True)
os.environ["STANZA_RESOURCES_DIR"] = str(MD / "stanza"); os.environ["HF_HUB_OFFLINE"] = "1"
import librosa, numpy as np, soundfile as sf, torch
spec = importlib.util.spec_from_file_location("tn", P / ".mimvox-source/engine/src/mimvox_engine/backends/omnivoice_text.py")
tn = importlib.util.module_from_spec(spec); spec.loader.exec_module(tn)
from holos.models import HolosTTS, VoiceEncoder
from ipa_uk import ipa
from ukrainian_word_stress import Stressifier

SR, MAX_SPEED, MIN_SPEED = 24000, 1.5, 0.75
VOICES = json.loads((P / "voices.json").read_text(encoding="utf-8"))  # voice registry
MODES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["directed", "auto"]
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
model = HolosTTS(MD / "holos.pt", device="cpu", voices_path=MD / "voices.pt"); enc = VoiceEncoder(MD / "voice_encoder.pt", device="cpu")
stress = Stressifier()
dub = json.loads((DIR / "dub-uk.json").read_text(encoding="utf-8"))
orig = json.loads((DIR / "lines.json").read_text(encoding="utf-8"))
vocals, _ = librosa.load(DIR / "sep/htdemucs/clip/vocals.wav", sr=SR)
_voices = {}


def voice(actor, emo):
    key = (actor, emo)
    if key not in _voices:
        v = VOICES[actor]
        if "reference" in v:
            ref = P / v["reference"]
        else:
            ref = P / v["references"] / f"{emo}.wav"
            ref = ref if ref.exists() else P / v["references"] / "neutral.wav"
        with torch.inference_mode():
            _voices[key] = enc.encode(str(ref))
    return _voices[key]


def auto_emotion(r, speaker):
    """Emotion of the English original phrase r."""
    emo = r["emotion"]
    if r["arousal"] >= 0.85 and emo in ("sad", "fearful", "angry"):
        emo = "fearful"  # screaming: the label model calls it sad; valence is no help (0.64-0.77 on screams)
    return emo if emo in ("neutral", "happy", "sad", "angry", "fearful", "disgusted") else "neutral"


def phon(t):
    t = unicodedata.normalize("NFC", t); t = tn._uk(t); t = re.sub(r"\s+", " ", t).strip(); return ipa(stress(t))


def speak(text, v, speed):
    out, gap = [], np.zeros(int(0.12 * SR / speed), np.float32)
    for p in [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p]:
        with torch.inference_mode():
            a = model.generate(phon(p), v, speed=speed).squeeze().float().numpy()
        out += [librosa.effects.trim(a, top_db=40)[0], gap]
    return np.concatenate(out[:-1])


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)) + 1e-9)


def fit(text, v, target):
    """Voice text so it lasts exactly target seconds: Holos speed first (natural), then a small time-stretch."""
    speed = 1.0; a = speak(text, v, speed)
    for _ in range(3):  # Holos speed is not exactly linear in duration
        ratio = len(a) / SR / target
        if abs(ratio - 1) < 0.04 or speed in (MIN_SPEED, MAX_SPEED):
            break
        speed = float(np.clip(speed * ratio, MIN_SPEED, MAX_SPEED)); a = speak(text, v, speed)
    rate = len(a) / SR / target
    if abs(rate - 1) > 0.01:
        a = librosa.effects.time_stretch(a, rate=rate)
    n = int(target * SR); a = np.pad(a, (0, max(0, n - len(a))))[:n]
    f = min(int(0.01 * SR), n // 4); a[:f] *= np.linspace(0, 1, f); a[n - f:] *= np.linspace(1, 0, f)
    return a, speed, rate


orig_by_id = {r["id"]: r for r in orig}
dubbed = {ln["id"] for ln in dub["lines"]}
for mode in MODES:
    track = np.zeros(len(vocals), np.float32); report = []
    for ln in dub["lines"]:
        o = orig_by_id[ln["id"]]
        emo = ln["directed"] if mode == "directed" else auto_emotion(o, ln["speaker"])
        v = voice(dub["voices"][ln["speaker"]], emo)
        a, speed, rate = fit(ln["uk"], v, o["end"] - o["start"])
        ref = vocals[int(o["start"] * SR):int(o["end"] * SR)]
        a = a * min(rms(ref) / rms(a), 0.98 / np.abs(a).max())  # loudness of the original phrase
        s = int(o["start"] * SR); track[s:s + len(a)] += a[:len(track) - s]
        report.append(dict(id=ln["id"], emotion=emo, slot_s=round(o["end"] - o["start"], 2), holos_speed=round(speed, 2),
                           stretch=round(rate, 2), warn=not 0.8 <= rate <= 1.25 or speed in (MIN_SPEED, MAX_SPEED)))
        print(mode, report[-1], flush=True)
    for o in orig:  # nonverbal phrases (screams, sobs, breaths) have no language: keep the original
        if o["id"] not in dubbed:
            s, e = int(o["start"] * SR), int(o["end"] * SR); track[s:e] += vocals[s:e]
    sf.write(OUT / f"dialogue-{mode}.wav", track, SR)
    json.dump(report, open(OUT / f"report-{mode}.json", "w"), indent=1)
