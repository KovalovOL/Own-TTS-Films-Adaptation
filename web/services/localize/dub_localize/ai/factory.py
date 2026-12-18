"""Factory of localization models.

Which model is used is configuration, not code:
  * profiles.toml (next to this file, or LOC_PROFILES=/path/to/file.toml) lists named profiles;
  * [chain] main + fallbacks is the default order; LOC_PROFILE=<name> puts that profile first.
A new API kind = one class in providers/ decorated with @register("<provider name>"). A new model of an existing
kind = a new [profiles.<name>] block, no code.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from .base import LLM, Profile

_PROVIDERS: dict[str, type[LLM]] = {}
DEFAULT_PROFILES = Path(__file__).with_name("profiles.toml")


def register(name: str):
    def deco(cls: type[LLM]) -> type[LLM]:
        _PROVIDERS[name] = cls
        return cls
    return deco


def _load_providers() -> None:
    from .providers import openai_compatible  # noqa: F401  (registers itself)


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path or os.environ.get("LOC_PROFILES") or DEFAULT_PROFILES)
    with open(path, "rb") as f:
        return tomllib.load(f)


def profiles(path=None) -> dict[str, Profile]:
    cfg = load_config(path)
    return {name: Profile(name=name, **opts) for name, opts in cfg.get("profiles", {}).items()}


def create(name: str, path=None) -> LLM:
    _load_providers()
    ps = profiles(path)
    if name not in ps:
        raise KeyError(f"unknown localization profile {name!r}; known: {', '.join(ps)}")
    p = ps[name]
    if p.provider not in _PROVIDERS:
        raise KeyError(f"profile {name!r}: unknown provider {p.provider!r}; known: {', '.join(_PROVIDERS)}")
    return _PROVIDERS[p.provider](p)


def chain(first: str | None = None, path=None) -> list[LLM]:
    """Models to try in order: `first` (or LOC_PROFILE), then the configured main and fallbacks."""
    cfg = load_config(path)
    order = [first or os.environ.get("LOC_PROFILE") or "", cfg["chain"]["main"], *cfg["chain"].get("fallbacks", [])]
    seen, out = set(), []
    for n in order:
        if n and n not in seen:
            seen.add(n)
            out.append(create(n, path))
    return out
