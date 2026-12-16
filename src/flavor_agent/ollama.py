# -*- coding: utf-8 -*-
"""Local Ollama client with model selection and JSON-constrained output.

The analysis itself is deterministic; this client only does planning, intent
resolution and narrative summarisation. It deliberately avoids the OpenAI
SDK so that the toolkit works with a bare Python install.
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import json
import re
import urllib.request
from typing import Any


def extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort JSON extraction from an LLM reply (fences / stray text ok)."""
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    # Prefer the outermost JSON object.
    start, end = s.find("{"), s.rfind("}")
    if start >= 0 and end > start:
        candidate = s[start:end + 1]
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    # Last resort: first complete object found by scanning braces.
    depth, begin = 0, -1
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                begin = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and begin >= 0:
                try:
                    obj = json.loads(s[begin:i + 1])
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    begin = -1
    return None


class OllamaClient:
    """Thin wrapper around Ollama's /api/chat and /api/tags endpoints."""

    def __init__(self, model: str,
                 base_url: str = "http://127.0.0.1:11434",
                 timeout: int = 300):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.last_usage: dict[str, Any] = {}

    @classmethod
    def list_models(cls, base_url: str = "http://127.0.0.1:11434") -> list[str]:
        req = urllib.request.Request(base_url.rstrip("/") + "/api/tags")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in data.get("models", [])]

    def chat(self, system: str, user: str, *,
             json_mode: bool = False,
             temperature: float = 0.1) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": temperature},
        }
        if json_mode:
            body["format"] = "json"
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/api/chat", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.last_usage = {
            "model": data.get("model", self.model),
            "total_duration_sec": round(data.get("total_duration", 0) / 1e9, 3),
            "load_duration_sec": round(data.get("load_duration", 0) / 1e9, 3),
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "done_reason": data.get("done_reason", ""),
        }
        content = data.get("message", {}).get("content", "")
        return str(content).strip()
