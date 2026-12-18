"""Publish the voices and engine weights this project already has into the model registry (models bucket).

  .runtime/app/bin/python dubbing/scripts/seed_models.py        (infra up; uses DUB_* settings, defaults = localhost)

Voices: vitovska (6 emotion references), stupka (one reference). Consent for both was arranged by the project owner.
Engines: holos 0.4 (weights + stanza resources), bandit-v2 checkpoint-multi.
"""
from pathlib import Path

from dubcore.config import settings
from dubcore.models import ModelStore
from dubcore.storage import open_storage

ROOT = Path(__file__).resolve().parents[2]
s = settings()
ms = ModelStore(open_storage(s), s)

lib = ROOT / "samples/04-vitovska-emotion-library/references"
emos = sorted(p.stem for p in lib.glob("*.wav"))
ms.publish_voice("vitovska", "2026-12-17", {
    "voice_id": "vitovska", "type": "holos-zero-shot", "engine_version": "0.4", "gender": "female",
    "languages": ["uk"], "emotions": {e: f"refs/{e}.wav" for e in emos},
    "consent": "arranged by the project owner", "source": "interview with Zhadan, separated (spec.md)"},
    {f"refs/{e}.wav": lib / f"{e}.wav" for e in emos})
ref = ROOT / "samples/03-stupka-first-test/references/intimate-kryla.wav"
ms.publish_voice("stupka", "2026-12-17", {
    "voice_id": "stupka", "type": "holos-zero-shot", "engine_version": "0.4", "gender": "male", "languages": ["uk"],
    "emotions": {"neutral": "refs/neutral.wav"}, "consent": "arranged with the actor's representatives",
    "source": "YouTube interviews (spec.md)"}, {"refs/neutral.wav": ref})
for name, ver, src in (("holos", "0.4", ROOT / ".runtime/models/holos"),
                       ("bandit-v2", "checkpoint-multi", ROOT / ".runtime/models/bandit-v2")):
    if not ms.has_engine(name, ver):
        print("uploading", name, ver); ms.publish_engine(name, ver, src)
print({k: (v["version"], v["gender"], sorted(v["emotions"])) for k, v in ms.voices().items()})
