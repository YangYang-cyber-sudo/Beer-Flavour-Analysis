# -*- coding: utf-8 -*-
"""OpenAI-compatible hosted LLM client (Zhipu / DeepSeek).

API keys are read from environment variables only, never hardcoded. This
client has the same ``chat(system, user, json_mode, temperature)`` interface as
:class:`flavor_agent.ollama.OllamaClient`, so the planner, intent resolver and
summariser can run on a hosted model without touching the deterministic tools.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from .ollama import OllamaClient

PROVIDERS: dict[str, dict[str, str]] = {
    "hub": {
        "base_url": "https://tokenhub.tencentmaas.com/v1",
        "key_env": "TOKENHUB_API_KEY",
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "key_env": "ZHIPU_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
    },
}


def _resolve(model: str) -> tuple[str, str, str]:
    """Return (provider, api_model, endpoint_base) for a model identifier.

    Accepted forms:
      hub:deepseek-v4-pro-0813   hub:hy4   hub:glm-5.3-flash
      zhipu:glm-4.5-flash        deepseek:deepseek-v4-pro
    Bare names: hub-hosted model ids (deepseek-*, hy*, glm-5*, kimi-*) route to
    TokenHub; bare glm-4.* routes to the free Zhipu endpoint. Everything else
    is treated as a local Ollama model (provider='ollama').
    """
    m = model.strip()
    if ":" in m:
        prefix, rest = m.split(":", 1)
        if prefix in PROVIDERS and rest:
            p = PROVIDERS[prefix]
            return prefix, rest, p["base_url"]
    # Hub-hosted model families that would otherwise hit an exhausted official key.
    if (m.startswith(("hy", "kimi", "glm-5")) or
            m.startswith("deepseek-v4") or m == "deepseek-v4-pro"):
        p = PROVIDERS["hub"]
        return "hub", m, p["base_url"]
    if m.startswith("glm-"):
        p = PROVIDERS["zhipu"]
        return "zhipu", m, p["base_url"]
    if m.startswith("deepseek"):
        p = PROVIDERS["deepseek"]
        return "deepseek", m, p["base_url"]
    return "ollama", m, ""


class OpenAICompatibleClient:
    """Thin wrapper over an OpenAI-style /chat/completions endpoint."""

    def __init__(self, model: str, provider: str, base_url: str, *,
                 timeout: int = 180, max_tokens: int = 6000):
        self.model = model
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.key_env = PROVIDERS[provider]["key_env"]
        self.last_usage: dict[str, Any] = {}
        key = os.environ.get(self.key_env, "").strip()
        if not key:
            raise RuntimeError(f"环境变量 {self.key_env} 未设置")

    def chat(self, system: str, user: str, *,
             json_mode: bool = False, temperature: float = 0.1) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.max_tokens,
        }
        # Reasoning models ignore/soft-reject temperature; send it only for
        # non-reasoning hosted models to avoid 4xx responses.
        if "flash" not in self.model:
            body["temperature"] = temperature
        if json_mode and "flash" not in self.model:
            body["response_format"] = {"type": "json_object"}

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + os.environ[self.key_env]})
        # The host routes outbound HTTPS through a local proxy that intermittently
        # returns 502, and the free tier enforces a per-minute rate limit (429).
        # Retry transient errors with backoff; honour Retry-After when present.
        data = None
        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 429:
                    wait = float(exc.headers.get("Retry-After", 0) or 0)
                    wait = wait if wait > 0 else 12 * (attempt + 1)
                elif 500 <= exc.code < 600:
                    wait = 2 * (attempt + 1)
                else:
                    raise  # 401/400/404 etc. are not transient
                if attempt < 5:
                    time.sleep(min(wait, 60))
            except Exception as exc:  # URLError / socket timeouts
                last_exc = exc
                if attempt < 5:
                    time.sleep(2 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"API 请求失败（重试6次）：{last_exc}")

        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError):
            raise RuntimeError(f"API 返回异常：{str(data)[:300]}")
        content = msg.get("content") or ""
        # Some reasoning endpoints only fill reasoning_content when truncated.
        if not str(content).strip():
            content = msg.get("reasoning_content") or ""
        usage = data.get("usage", {}) or {}
        self.last_usage = {
            "model": data.get("model", self.model),
            "provider": self.provider,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}
                                 ).get("reasoning_tokens", 0),
        }
        return str(content).strip()


def make_client(model: str, base_url: str = "http://127.0.0.1:11434", *,
                timeout: int = 300, max_tokens: int = 6000):
    """Factory: hosted models use API keys, everything else uses Ollama."""
    provider, api_model, endpoint = _resolve(model)
    if provider == "ollama":
        return OllamaClient(api_model, base_url, timeout=timeout)
    return OpenAICompatibleClient(api_model, provider, endpoint,
                                  timeout=timeout, max_tokens=max_tokens)


def is_hosted(model: str) -> bool:
    return _resolve(model)[0] != "ollama"
