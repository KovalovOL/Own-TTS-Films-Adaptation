import os, re, json, unicodedata, importlib.util
from pathlib import Path
P = Path(__file__).resolve().parents[1]; MD = P / ".runtime/models/holos"; OUT = P / "samples/02-emotions-actor-clips/raw"
os.environ["STANZA_RESOURCES_DIR"] = str(MD / "stanza"); os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, soundfile as sf, torch, librosa
spec = importlib.util.spec_from_file_location("tn", P / ".mimvox-source/engine/src/mimvox_engine/backends/omnivoice_text.py")
tn = importlib.util.module_from_spec(spec); spec.loader.exec_module(tn)
from holos.models import HolosTTS, VoiceEncoder
from ipa_uk import ipa
from ukrainian_word_stress import Stressifier
torch.set_num_threads(int(os.environ.get("TTS_THREADS", 7)))
model = HolosTTS(MD / "holos.pt", device="cpu", voices_path=MD / "voices.pt"); enc = VoiceEncoder(MD / "voice_encoder.pt", device="cpu")
stress = Stressifier(); OUT.mkdir(parents=True, exist_ok=True)
def phon(t):
    t = unicodedata.normalize("NFC", t); t = tn._uk(t); t = re.sub(r"\s+", " ", t).strip(); return ipa(stress(t))

SHARED = "Я не думав, що ти прийдеш сьогодні. Ми ж домовлялися на завтра."
EMO = {  # own line, prosody score weights on z[f0_mean, f0_spread, energy, rate], mild tweaks
 "01-neutral":  ("Потяг до Києва відправляється о сьомій ранку з третьої платформи.", None, dict()),
 "02-joy":      ("Це просто неймовірно! Ми таки зробили це, чуєш? Ми виграли!", [1, 1, .5, .5], dict(rng=1.2, shift=1.06, energy=1.15, speed=1.05)),
 "03-anger":    ("Скільки можна повторювати? Я ж просив тебе не чіпати мої речі!", [.5, 0, 1, .7], dict(rng=1.1, shift=1.03, energy=1.3, speed=1.08)),
 "04-sadness":  ("Його вже не повернеш... Я так і не встиг сказати йому найголовніше.", [-1, -1.2, -1, -.8], dict(rng=0.9, shift=0.98, energy=0.95, speed=0.9)),
 "05-surprise": ("Що? Ти серйозно? Звідки ти взагалі про це дізнався?", [.8, 1.5, 0, 0], dict(rng=1.25, shift=1.07, energy=1.1, speed=1.0)),
 "06-serious":  ("Слухай мене уважно. Від цього рішення залежить життя людей.", [-1.2, -.8, 1, -.5], dict(rng=1.0, shift=0.98, energy=1.15, speed=0.92)),
}

with torch.inference_mode():
    actor = enc.encode(str(P / "data/actor/reference/reference.wav"))
    full, sr = sf.read(P / "data/actor/reference/reference-10min.wav", dtype="float32")
    win, hop = 8 * sr, 4 * sr; bank = []
    probe = model._prepare_inputs(phon(SHARED), actor)
    for i in range(0, len(full) - win, hop):
        seg = full[i:i + win]; rms = librosa.feature.rms(y=seg)[0]
        if (rms > 0.25 * np.percentile(rms, 95)).mean() < 0.6: continue   # skip pauses / non-speech
        v = enc.encode(torch.from_numpy(librosa.feature.melspectrogram(y=seg, sr=sr)).float()) if False else None
        sf.write("/private/tmp/claude-501/s/655042593514/scratchpad/_w.wav", seg, sr)
        v = enc.encode("/private/tmp/claude-501/s/655042593514/scratchpad/_w.wav")
        mixv = actor.clone(); mixv[:, 128:] = v[:, 128:]
        _, f0, en, _, wl = model.encode(probe[0], mixv, probe[2], 1.0)
        lf = torch.log(f0[f0 > 1])
        bank.append(dict(start=i / sr, v=mixv, feat=[lf.mean().item(), lf.std().item(), en.mean().item(), -wl.item()]))
    F = np.array([b["feat"] for b in bank]); Z = (F - F.mean(0)) / F.std(0)
    print("bank windows:", len(bank), flush=True)

    used, chosen = set(), {}
    for name, (_, w, _) in EMO.items():
        s = -np.abs(Z).sum(1) if w is None else Z @ np.array(w)
        for j in np.argsort(-s):
            if j not in used and all(abs(bank[j]["start"] - bank[u]["start"]) >= 8 for u in used): break
        used.add(j); chosen[name] = j
        print(name, "clip @", bank[j]["start"], "s  z=", np.round(Z[j], 2), flush=True)

    def synth(text, v, rng=1.0, shift=1.0, energy=1.0, speed=1.0):
        tok, vt, ln = model._prepare_inputs(phon(text), v)
        aln, f0, en, va, _ = model.encode(tok, vt, ln, speed)
        vo = f0 > 1; lf = torch.log(f0.clamp(min=1)); m = lf[vo].mean()
        f0 = torch.where(vo, (m + rng * (lf - m) + np.log(shift)).exp(), f0)
        w = model.decoder(aln, f0, en * energy, va).squeeze().float().numpy(); return w * 0.9 / np.abs(w).max()

    gap = np.zeros(int(0.8 * 24000), np.float32); shared_all, own_all = [], []
    meta = {}
    for name, (own, _, tw) in EMO.items():
        b = bank[chosen[name]]
        a = synth(SHARED, b["v"], **tw); o = synth(own, b["v"], **tw)
        sf.write(OUT / f"{name}-shared.wav", a, 24000); sf.write(OUT / f"{name}-own.wav", o, 24000)
        shared_all += [a, gap]; own_all += [o, gap]
        sf.write(OUT / f"_clip-{name}.wav", full[int(b['start']*sr):int(b['start']*sr)+win], sr)
        meta[name] = dict(clip_start_s=b["start"], tweaks=tw, own_text=own)
    sf.write(OUT / "ALL-shared-line.wav", np.concatenate(shared_all), 24000)
    sf.write(OUT / "ALL-own-lines.wav", np.concatenate(own_all), 24000)
    json.dump(dict(shared_text=SHARED, emotions=meta), open(OUT / "settings.json", "w"), ensure_ascii=False, indent=1)
    torch.save({n: bank[j]["v"] for n, j in chosen.items()}, OUT / "emotion-voices.pt")
