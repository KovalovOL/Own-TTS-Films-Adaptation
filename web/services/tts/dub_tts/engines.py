"""TTS engines behind one interface. Factory by the voice manifest's `type`.

holos-zero-shot: Holos (MIT) + a reference clip per emotion from the voice registry. Engine weights come from the
model registry (engines/holos/<version>/: holos.pt, voice_encoder.pt, voices.pt, stanza/).
A fine-tuned engine (from the training use case) = a new class registered for its manifest type.
"""
from __future__ import annotations

import importlib.util
import os
import re
import unicodedata
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from dubcore.hardware import ModelReq
from dubcore.models import Voice

HOLOS = ModelReq("holos", ("cuda", "cpu"), min_free_gb=2,
                 why_not={"mps": "not validated on MPS yet; CPU is ~real time for this model"})


class Normalizer:
    """Text -> what the phonemizer reads. DUB_TEXT_NORMALIZER = basic | mimvox.
    basic: our own (Unicode, quotes, dashes, spacing). Numbers are written out by the localization prompt.
    mimvox: the normalizer from the earlier Mimvox experiments, PolyForm Noncommercial: research only,
            path in DUB_MIMVOX_TEXT (omnivoice_text.py)."""

    def __init__(self, kind: str | None = None):
        self.kind = kind or os.environ.get("DUB_TEXT_NORMALIZER", "basic")
        self._uk = None
        if self.kind == "mimvox":
            spec = importlib.util.spec_from_file_location("omnivoice_text", os.environ["DUB_MIMVOX_TEXT"])
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            self._uk = mod._uk

    def __call__(self, t: str) -> str:
        t = unicodedata.normalize("NFC", t)
        t = t.replace("’", "'").replace("ʼ", "'").replace("—", ", ").replace("–", ", ").replace("…", "...")
        t = re.sub(r"[«»\"“”„]", "", t)
        if self._uk:
            t = self._uk(t)
        if re.search(r"\d", t):
            raise ValueError(f"digits in a line for TTS (the localizer must write numbers as words): {t!r}")
        return re.sub(r"\s+", " ", t).strip()


class Engine(ABC):
    sr: int

    @abstractmethod
    def speak(self, text: str, voice: Voice, emotion: str, speed: float) -> np.ndarray:
        """Mono float32 at self.sr."""


class HolosEngine(Engine):
    sr = 24000

    def __init__(self, model_dir: Path, device: str):
        os.environ["STANZA_RESOURCES_DIR"] = str(model_dir / "stanza")
        import torch  # noqa: F401
        from holos.models import HolosTTS, VoiceEncoder
        from ipa_uk import ipa
        from ukrainian_word_stress import Stressifier

        self.device = device
        self.model = HolosTTS(model_dir / "holos.pt", device=device, voices_path=model_dir / "voices.pt")
        self.enc = VoiceEncoder(model_dir / "voice_encoder.pt", device=device)
        self.stress, self.ipa, self.norm = Stressifier(), ipa, Normalizer()
        self._emb: dict[tuple, object] = {}

    def embedding(self, voice: Voice, emotion: str):
        ref = voice.reference(emotion)
        key = (voice.voice_id, voice.version, str(ref))
        if key not in self._emb:
            import torch
            with torch.inference_mode():
                self._emb[key] = self.enc.encode(str(ref))
        return self._emb[key]

    def phon(self, t: str) -> str:
        return self.ipa(self.stress(self.norm(t)))

    def speak(self, text, voice, emotion, speed):
        import librosa
        import torch

        v = self.embedding(voice, emotion)
        gap = np.zeros(int(0.12 * self.sr / speed), np.float32)
        out = []
        for p in [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p]:
            with torch.inference_mode():
                a = self.model.generate(self.phon(p), v, speed=speed).squeeze().float().cpu().numpy()
            out += [librosa.effects.trim(a, top_db=40)[0], gap]
        return np.concatenate(out[:-1]) if out else np.zeros(1, np.float32)


ENGINES = {"holos-zero-shot": ("holos", HolosEngine)}
