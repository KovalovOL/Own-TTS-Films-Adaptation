"""The interface every localization model implements. Code outside ai/ talks only to LLM and gets LLMResponse."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Profile:
    """One entry of profiles.toml: which provider class, which model, and its options."""
    name: str
    provider: str
    model: str
    base_url: str = ""
    api_key_env: str = ""
    temperature: float = 0.3
    max_tokens: int = 8192
    max_tokens_param: str = "max_tokens"  # OpenAI's newer models take "max_completion_tokens"
    price_in: float = 0.0    # USD per 1M input tokens, for the cost shown in the logs (0 = free / unknown)
    price_out: float = 0.0   # USD per 1M output tokens
    json_mode: str = "json_object"      # json_object | none
    timeout_s: float = 120
    extra: dict = field(default_factory=dict)  # sent as-is in the request body (e.g. reasoning_effort)


@dataclass
class LLMResponse:
    text: str
    data: dict | None
    model: str
    profile: str
    latency_s: float
    usage: dict


class LLMError(RuntimeError):
    pass


class LLM(ABC):
    def __init__(self, profile: Profile):
        self.profile = profile
        self.notify = lambda message: None   # set by the caller to show waits (rate limits) on the monitor

    @property
    def name(self) -> str:
        return f"{self.profile.name} ({self.profile.model})"

    @abstractmethod
    def chat(self, system: str, user: str) -> LLMResponse:
        """One chat turn; data holds the parsed JSON object of the answer (None if it is not valid JSON)."""


def parse_json(text: str) -> dict | None:
    """The JSON object in a model answer: drops <think> blocks and ``` fences, takes the outermost {...}."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
