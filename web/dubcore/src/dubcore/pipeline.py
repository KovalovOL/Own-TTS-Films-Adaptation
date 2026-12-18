"""The dubbing pipeline as data: steps, their dependencies, which service runs them, and the artifacts they exchange.

All artifact keys are relative to the job prefix `<job_id>/` in the `jobs` bucket. A step may read only the
artifacts of steps it depends on (directly or not) and writes only its own. Changing the pipeline means editing
STEPS; the database, the workers and the monitor page follow it.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    name: str
    service: str
    deps: tuple[str, ...]
    title: str
    writes: tuple[str, ...]
    # rough cost used until there is history: fixed seconds + seconds per second of clip, per device kind
    cost: dict[str, tuple[float, float]]


STEPS: tuple[Step, ...] = (
    Step("ingest", "media", (), "Cut and extract audio",
         ("media/clip.mp4", "media/audio.wav", "media/meta.json"),
         {"cpu": (3, 0.1)}),
    Step("separate", "separate", ("ingest",), "Separate dialogue from music and effects",
         ("sep/vocals.wav", "sep/no_vocals.wav", "sep/bandit/speech.wav", "sep/bandit/music.wav", "sep/bandit/sfx.wav"),
         {"cuda": (15, 0.15), "mps": (15, 1.0), "cpu": (15, 1.6)}),
    Step("analyze", "analyze", ("separate",), "Find phrases, words, speakers, emotions",
         ("analysis/lines.json", "analysis/words.json"),
         {"cuda": (25, 0.2), "mps": (40, 1.0), "cpu": (40, 1.5)}),
    Step("bed", "separate", ("separate", "analyze"), "Build background bed (room tone)",
         ("bed/background.wav", "bed/report.json"),
         {"cuda": (5, 0.1), "mps": (8, 0.3), "cpu": (8, 0.4)}),
    Step("localize", "localize", ("analyze",), "Localize lines to Ukrainian (LLM)",
         ("loc/uk.json", "loc/report.json"),
         {"cpu": (8, 0.05)}),
    Step("tts", "tts", ("localize",), "Voice lines fitted to their slots",
         ("tts/report.json", "tts/lines/"),
         {"cuda": (15, 0.3), "mps": (20, 1.2), "cpu": (20, 1.5)}),
    Step("refit", "localize", ("tts",), "Rewrite lines that did not fit",
         ("loc/uk.json", "loc/refit.json"),
         {"cpu": (5, 0.02)}),
    Step("retts", "tts", ("refit",), "Re-voice rewritten lines, assemble dialogue",
         ("tts/report.json", "tts/dialogue.wav"),
         {"cuda": (10, 0.1), "mps": (15, 0.3), "cpu": (15, 0.4)}),
    Step("enhance", "enhance", ("retts",), "Restore voice quality (Sidon)",
         ("enh/dialogue.wav",),
         {"cuda": (20, 0.3), "mps": (30, 2.0), "cpu": (30, 3.2)}),
    Step("mix", "media", ("bed", "enhance"), "Mix and mux the dubbed video",
         ("out/dubbed.mp4", "out/dialogue.wav"),
         {"cpu": (3, 0.1)}),
)

BY_NAME = {s.name: s for s in STEPS}
SERVICES = sorted({s.service for s in STEPS})


def downstream(name: str) -> list[str]:
    """Every step that depends on name, directly or not (in pipeline order)."""
    out: set[str] = set()
    changed = True
    while changed:
        changed = False
        for s in STEPS:
            if s.name not in out and (name in s.deps or out & set(s.deps)):
                out.add(s.name); changed = True
    return [s.name for s in STEPS if s.name in out]


def default_estimate(name: str, device_kind: str, clip_s: float) -> float:
    cost = BY_NAME[name].cost
    fixed, per = cost.get(device_kind) or cost.get("cpu") or next(iter(cost.values()))
    return fixed + per * clip_s
