"""TTS service (torch 2.11 "holos" environment).

tts:   loc/uk.json -> tts/lines/<id>.wav, each lasting exactly its phrase slot, and tts/report.json
       (natural_s = length at natural pace; the refit step rewrites lines that needed > 1.3x speed-up).
retts: re-voices the lines refit changed, then assembles tts/dialogue.wav: every dub line at its phrase start,
       at the loudness of the original phrase; nonverbal phrases (screams, breaths) keep the original sound.
"""
from __future__ import annotations

import os

import numpy as np

from dubcore import audio
from dubcore.worker import StepContext, Worker

from .engines import ENGINES

MAX_SPEED, MIN_SPEED = 1.5, 0.75


class Engines:
    def __init__(self, w: "TTSWorker"):
        self.w, self.loaded = w, {}

    def for_voice(self, ctx, voice):
        typ = voice.manifest["type"]
        if typ not in ENGINES:
            raise ValueError(f"voice {voice.voice_id}: no engine for type {typ!r}")
        name, cls = ENGINES[typ]
        ver = voice.manifest.get("engine_version") or os.environ.get(f"DUB_{name.upper()}_VERSION", "0.4")
        key = (name, ver)
        from .engines import HOLOS
        c = ctx.device(HOLOS)
        if key not in self.loaded:
            ctx.progress(None, f"loading {name} {ver} on {c.device}")
            self.loaded[key] = cls(self.w.models.engine(name, ver), c.device)
        return self.loaded[key]


def fit(eng, text, voice, emotion, target):
    """Voice text to last exactly target seconds: engine speed first (natural), then a small time-stretch."""
    import librosa

    sr = eng.sr
    speed = 1.0
    a = eng.speak(text, voice, emotion, speed)
    natural = len(a) / sr
    for _ in range(3):  # speed is not exactly linear in duration
        ratio = len(a) / sr / target
        if abs(ratio - 1) < 0.04 or speed in (MIN_SPEED, MAX_SPEED):
            break
        speed = float(np.clip(speed * ratio, MIN_SPEED, MAX_SPEED))
        a = eng.speak(text, voice, emotion, speed)
    rate = len(a) / sr / target
    if abs(rate - 1) > 0.01:
        a = librosa.effects.time_stretch(a, rate=rate)
    n = int(target * sr)
    a = audio.fit_length(a, n).copy()
    f = min(int(0.01 * sr), n // 4)
    a[:f] *= np.linspace(0, 1, f); a[n - f:] *= np.linspace(1, 0, f)
    return a, {"natural_s": round(natural, 2), "speed": round(speed, 2), "stretch": round(rate, 3)}


def voice_lines(ctx: StepContext, ids: set[str] | None, base: float, span: float) -> list[dict]:
    doc = ctx.load_json("loc/uk.json")
    todo = [l for l in doc["lines"] if ids is None or l["id"] in ids]
    report = []
    for k, l in enumerate(todo):
        if not l.get("voice"):
            raise ValueError(f"{l['id']}: no voice for speaker {l['speaker']} (set settings.voices or settings.cast)")
        voice = ctx.models.voice(l["voice"])
        eng = ctx.w.e.for_voice(ctx, voice)
        a, info = fit(eng, l["uk"], voice, l["emotion"], l["end"] - l["start"])
        audio.save(ctx.path(f"tts/lines/{l['id']}.wav"), a, eng.sr)
        ctx.save(f"tts/lines/{l['id']}.wav")
        warn = not 0.8 <= info["stretch"] <= 1.25 or info["speed"] in (MIN_SPEED, MAX_SPEED)
        report.append({"id": l["id"], "uk": l["uk"], "voice": l["voice"], "emotion": l["emotion"],
                       "slot_s": round(l["end"] - l["start"], 2),
                       **info, "warn": warn})
        ctx.progress(base + span * (k + 1) / len(todo), f"{l['id']}: speed {info['speed']}, stretch {info['stretch']}")
    return report


def step_tts(ctx: StepContext) -> str:
    report = voice_lines(ctx, None, 0.0, 1.0)
    ctx.save_json("tts/report.json", report)
    return f"{len(report)} lines, {sum(r['warn'] for r in report)} with a hard fit"


def stale_lines(doc: dict, report: dict, refit_changed: set[str]) -> set[str]:
    """Lines whose voiced take no longer matches the text: rewritten by refit or edited by hand on the monitor.
    Reports from before the text was recorded fall back to refit's list."""
    out = set()
    for l in doc["lines"]:
        r = report.get(l["id"])
        if r is None:
            out.add(l["id"])
        elif "uk" not in r:
            if l["id"] in refit_changed:
                out.add(l["id"])
        elif (r["uk"], r.get("emotion"), r.get("voice")) != (l["uk"], l["emotion"], l["voice"]):
            out.add(l["id"])
    return out


def step_retts(ctx: StepContext) -> str:
    report = {r["id"]: r for r in ctx.load_json("tts/report.json")}
    doc = ctx.load_json("loc/uk.json")
    changed = stale_lines(doc, report, set(ctx.load_json("loc/refit.json").get("changed", [])))
    if changed:
        for r in voice_lines(ctx, changed, 0.0, 0.7):
            report[r["id"]] = dict(r, refit=True)
    ctx.progress(0.75, "assembling the dialogue track")
    lines = ctx.load_json("analysis/lines.json")["lines"]
    sr = 24000
    vocals = audio.load(ctx.fetch("sep/vocals.wav"), sr)
    track = np.zeros(len(vocals), np.float32)
    dubbed = set()
    for l in doc["lines"]:
        a = audio.load(ctx.fetch(f"tts/lines/{l['id']}.wav"), sr)
        s = int(l["start"] * sr)
        ref = vocals[s:s + len(a)]
        a = a * min(audio.rms(ref) / audio.rms(a), 0.98 / max(float(np.abs(a).max()), 1e-6))
        track[s:s + len(a)] += a[:len(track) - s]
        dubbed.add(l["id"])
    for o in lines:
        if o["id"] not in dubbed:  # nonverbal: keep the original
            s, e = int(o["start"] * sr), int(o["end"] * sr)
            track[s:e] += vocals[s:e]
    audio.save(ctx.path("tts/dialogue.wav"), track, sr)
    ctx.save("tts/dialogue.wav")
    ids = {l["id"] for l in doc["lines"]}
    rep = [report[k] for k in sorted(report) if k in ids]
    ctx.save_json("tts/report.json", rep)
    return f"re-voiced {len(changed)} lines; dialogue assembled, {sum(r['warn'] for r in rep)} hard fits left"


class TTSWorker(Worker):
    service = "tts"
    steps = {"tts": step_tts, "retts": step_retts}

    def setup(self):
        self.e = Engines(self)

    def expected_kinds(self):
        return ("cuda", "cpu")


def main() -> None:
    TTSWorker().run()
