# -*- coding: utf-8 -*-
"""Pluggable language layer.

The deterministic pipeline never needs the LLM. This layer only does two
lightweight jobs: interpret the user's question into an analysis target, and
polish the final narrative. Three providers:

  - "offline"  : no model, template-based (default, always works)
  - "ollama"   : local model via Ollama HTTP API
  - "deepseek" : OpenAI-compatible API

The provider is chosen in config.json. If the chosen provider is unreachable,
it falls back to offline templates automatically (no crash).
"""
from __future__ import annotations
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BEER_DATA = os.environ.get("BEER_DATA", os.path.join(HERE, "..", "data", "FINAL_DATASET.csv"))
GRAIN_NIR_ZIP = os.environ.get("GRAIN_NIR_ZIP", os.path.join(HERE, "..", "data", "sensAIfood_Perten.zip"))

import os
import json
import urllib.request
from typing import Any


class LanguageLayer:
    def __init__(self, config: dict):
        cfg = config.get("llm", {})
        self.provider = cfg.get("provider", "offline")
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.provider != "offline"

    def _call(self, system: str, user: str) -> str | None:
        try:
            if self.provider == "ollama":
                return self._ollama(system, user)
            if self.provider == "deepseek":
                return self._deepseek(system, user)
        except Exception:
            return None
        return None

    def _ollama(self, system: str, user: str) -> str:
        base = self.cfg.get("ollama", {}).get("base_url", "http://localhost:11434")
        model = self.cfg.get("ollama", {}).get("model", "qwen2.5:7b")
        payload = json.dumps({
            "model": model, "stream": False,
            "system": system, "prompt": user,
            "options": {"temperature": 0.2},
        }).encode("utf-8")
        req = urllib.request.Request(
            base.rstrip("/") + "/api/generate", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response", "")).strip()

    def _deepseek(self, system: str, user: str) -> str:
        base = self.cfg.get("deepseek", {}).get(
            "base_url", "https://api.deepseek.com/v1")
        model = self.cfg.get("deepseek", {}).get("model", "deepseek-chat")
        key = os.environ.get("DEEPSEEK_API_KEY", "")
        payload = json.dumps({
            "model": model, "stream": False, "temperature": 0.2,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }).encode("utf-8")
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()

    def interpret_question(self, question: str, sensory_columns: list[str]) -> str | None:
        """Return the column name the question refers to, or None to use offline resolver."""
        if not self.enabled:
            return None
        system = ("You map a user question to one exact column name from a list. "
                  "Reply with ONLY the column name, nothing else.")
        user = (f"Question: {question}\n\nCandidate columns:\n"
                + "\n".join(f"- {c}" for c in sensory_columns)
                + "\n\nExact column name:")
        out = self._call(system, user)
        if out and out in sensory_columns:
            return out
        return None

    def polish(self, section_title: str, facts: str) -> str | None:
        """Turn structured facts into one neutral paragraph. Falls back to None."""
        if not self.enabled:
            return None
        system = ("You write concise, neutral scientific prose in English. "
                  "Do not invent numbers. Do not add claims beyond the facts given. "
                  "Write one short paragraph (3-5 sentences).")
        user = f"Section: {section_title}\n\nFacts:\n{facts}\n\nParagraph:"
        return self._call(system, user)
