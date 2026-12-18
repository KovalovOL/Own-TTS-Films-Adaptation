"""Any OpenAI-compatible chat API: Groq, OpenRouter, OpenAI, a local vLLM / llama.cpp / Ollama server.

Standard library only (urllib), so the localize image stays small.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from ..base import LLM, LLMError, LLMResponse, parse_json
from ..factory import register


@register("openai_compatible")
class OpenAICompatibleLLM(LLM):
    RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}

    def chat(self, system: str, user: str) -> LLMResponse:
        p = self.profile
        key = os.environ.get(p.api_key_env, "") if p.api_key_env else ""
        if p.api_key_env and not key:
            raise LLMError(f"{p.name}: environment variable {p.api_key_env} is not set")
        body = {"model": p.model, "temperature": p.temperature, p.max_tokens_param: p.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **p.extra}
        if p.json_mode == "json_object":
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json", "User-Agent": "dub-localize/0.1"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = p.base_url.rstrip("/") + "/chat/completions"
        for attempt in range(4):
            t = time.time()
            req = urllib.request.Request(url, json.dumps(body).encode(), headers)
            try:
                with urllib.request.urlopen(req, timeout=p.timeout_s) as r:
                    res = json.load(r)
                break
            except urllib.error.HTTPError as e:
                detail = e.read()[:500].decode(errors="replace")
                if e.code == 400 and "json_validate_failed" in detail:
                    # the provider refused the model's own invalid JSON: count it as an invalid answer, not an error
                    return LLMResponse("", None, p.model, p.name, time.time() - t, {})
                if e.code == 429 and "Request too large" in detail:
                    # one request above the per-minute token cap: waiting cannot help, let the chain fall back
                    raise LLMError(f"{p.name}: request exceeds the provider's per-minute token limit: {detail[:200]}") from None
                if e.code in self.RETRY_STATUS and attempt < 3:
                    wait = min(float(e.headers.get("retry-after") or 2 ** attempt * 2), 30)
                    self.notify(f"{p.name}: HTTP {e.code} (rate limit), waiting {wait:.0f} s"
                                + (" — Groq free tier allows 1000 output tokens/min" if "api.groq.com" in p.base_url else ""))
                    time.sleep(wait)
                    continue
                raise LLMError(f"{p.name}: HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < 3:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise LLMError(f"{p.name}: {e}") from None
        text = res["choices"][0]["message"].get("content") or ""
        return LLMResponse(text, parse_json(text), res.get("model", p.model), p.name, round(time.time() - t, 2),
                           res.get("usage", {}))
