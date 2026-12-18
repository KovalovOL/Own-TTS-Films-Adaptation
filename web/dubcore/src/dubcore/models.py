"""Model registry in the `models` bucket. A model is a set of files plus a manifest.

  voices/<voice_id>/LATEST                 text: the current version (rollback = rewrite this one object)
  voices/<voice_id>/<version>/manifest.json
  voices/<voice_id>/<version>/...          files the manifest names (reference clips today, checkpoints later)
  engines/<engine>/<version>/...           mirrored third-party weights (holos, bandit, ...), pinned

Workers sync a prefix into DUB_CACHE_DIR once and reuse it (only changed objects are downloaded again).
Voice training (a separate use case) publishes with publish_voice(); this app only reads.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .storage import Storage

VOICE_TYPES = ("holos-zero-shot", "holos-finetuned")


@dataclass
class Voice:
    voice_id: str
    version: str
    dir: Path
    manifest: dict

    @property
    def gender(self) -> str | None:
        return self.manifest.get("gender")

    def reference(self, emotion: str) -> Path:
        """Reference clip for an emotion, falling back to neutral."""
        refs = self.manifest.get("emotions", {})
        rel = refs.get(emotion) or refs.get("neutral") or next(iter(refs.values()))
        return self.dir / rel


class ModelStore:
    def __init__(self, storage: Storage, s: Settings):
        self.st, self.bucket, self.cache = storage, s.bucket_models, s.cache_dir

    def voices(self) -> dict[str, dict]:
        out = {}
        for key, _, _ in self.st.list(self.bucket, "voices/"):
            if key.endswith("/LATEST"):
                vid = key.split("/")[1]
                ver = self.st.get_bytes(self.bucket, key).decode().strip()
                out[vid] = self.st.get_json(self.bucket, f"voices/{vid}/{ver}/manifest.json") | {"version": ver}
        return out

    def voice(self, voice_id: str, version: str | None = None) -> Voice:
        version = version or self.st.get_bytes(self.bucket, f"voices/{voice_id}/LATEST").decode().strip()
        d = self.st.sync_prefix(self.bucket, f"voices/{voice_id}/{version}/", self.cache / "voices" / voice_id / version)
        return Voice(voice_id, version, d, json.loads((d / "manifest.json").read_text()))

    def engine(self, name: str, version: str) -> Path:
        return self.st.sync_prefix(self.bucket, f"engines/{name}/{version}/", self.cache / "engines" / name / version)

    def has_engine(self, name: str, version: str) -> bool:
        return bool(self.st.list(self.bucket, f"engines/{name}/{version}/"))

    # publishing (used by scripts/seed_models.py and, later, by the training use case)
    def publish_voice(self, voice_id: str, version: str, manifest: dict, files: dict[str, Path]) -> None:
        if manifest.get("type") not in VOICE_TYPES:
            raise ValueError(f"manifest type must be one of {VOICE_TYPES}")
        for rel, path in files.items():
            self.st.put_file(self.bucket, f"voices/{voice_id}/{version}/{rel}", path)
        self.st.put_json(self.bucket, f"voices/{voice_id}/{version}/manifest.json", manifest)
        self.st.put_bytes(self.bucket, f"voices/{voice_id}/LATEST", version.encode())

    def publish_engine(self, name: str, version: str, src: Path) -> None:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                self.st.put_file(self.bucket, f"engines/{name}/{version}/{p.relative_to(src).as_posix()}", p)
