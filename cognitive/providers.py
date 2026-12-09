"""
sonicai local model provider
============================
Connects LLMBridge to open-weight models running locally via Ollama —
no API keys, no cloud. Catalog and role routing adapted from the owner's
aiWei repo (Cognitia Plus, model_catalog.py).

The completer is injectable for tests: pass `opener=...` (a callable with
urllib.request.urlopen's signature) to simulate the Ollama HTTP contract.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable, Optional

Opener = Callable[..., object]


class ProviderError(Exception):
    """Raised when the local model runtime is unreachable or unusable."""


# Ordered catalog of open-weight GGUF models (name, ollama ref, role).
# Availability is derived from the real Ollama inventory, never assumed.
CATALOG = (
    ("Llama 3.1 8B Abliterated", "hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF:Q4_K_M", "general"),
    ("DeepSeek R1 Distill Qwen 7B", "hf.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF:Q4_K_M", "reasoning"),
    ("Qwen3 8B", "hf.co/unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL", "analysis"),
    ("Dolphin 3.0 Llama 3.1 8B", "hf.co/bartowski/Dolphin3.0-Llama3.1-8B-GGUF:Q4_K_M", "general"),
    ("Qwen2.5 Coder 7B", "hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M", "code"),
)

ROLE_PRIORITY = {
    "creative": ("general", "analysis", "reasoning"),
    "reasoning": ("reasoning", "analysis", "general"),
    "analysis": ("analysis", "reasoning", "general"),
    "code": ("code", "analysis", "general"),
}


def _normalize(name: str) -> str:
    name = name.lower().removeprefix("ollama:")
    return name[:-len(":latest")] if name.endswith(":latest") else name


def route_model(installed: list[str], mode: str = "creative") -> Optional[str]:
    """Pick an installed model by role priority; fall back to any installed."""
    by_norm = {_normalize(m): m for m in installed}
    for role in ROLE_PRIORITY.get(mode, ROLE_PRIORITY["creative"]):
        for _, ref, cat_role in CATALOG:
            if cat_role != role:
                continue
            match = by_norm.get(_normalize(ref))
            if match:
                return match
    return installed[0] if installed else None


class OllamaCompleter:
    """A Completer (prompt -> text) backed by a local Ollama server."""

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        system: Optional[str] = None,
        timeout: float = 120.0,
        temperature: float = 0.7,
        opener: Optional[Opener] = None,
    ):
        self.model = model or os.environ.get("SONICAI_OLLAMA_MODEL") or None
        self.host = (
            host
            or os.environ.get("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        ).rstrip("/")
        self.system = system or (
            "You are sonicai, a narrative engine. Write vivid, coherent prose "
            "that respects the scene constraints provided. Never contradict "
            "the established facts."
        )
        self.timeout = timeout
        self.temperature = temperature
        self._opener = opener or urllib.request.urlopen

    # -- Completer protocol ------------------------------------------- #

    def __call__(self, prompt: str) -> str:
        model = self.model or self.auto_model()
        return self.chat(prompt, model)

    def chat(self, prompt: str, model: str) -> str:
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": prompt},
            ],
        }
        data = self._post_json("/api/chat", payload)
        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(
                f"Ollama returned unusable output for model '{model}'"
            )
        return content

    # -- Inventory ----------------------------------------------------- #

    def list_installed(self) -> list[str]:
        data = self._get_json("/api/tags")
        models = data.get("models") or []
        return [m["name"] for m in models if isinstance(m.get("name"), str)]

    def auto_model(self, mode: str = "creative") -> str:
        try:
            installed = self.list_installed()
        except ProviderError:
            raise
        model = route_model(installed, mode)
        if not model:
            raise ProviderError(
                "Ollama is reachable but has no models installed. "
                "Run e.g.: ollama pull hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF:Q4_K_M"
            )
        return model

    # -- HTTP ----------------------------------------------------------- #

    def _get_json(self, path: str) -> dict:
        req = urllib.request.Request(self.host + path)
        return self._execute(req)

    def _post_json(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.host + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._execute(req)

    def _execute(self, req: urllib.request.Request) -> dict:
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            raise ProviderError(f"Ollama HTTP error {e.code} on {req.full_url}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise ProviderError(
                f"Ollama is not reachable at {self.host} — start it with 'ollama serve'"
            ) from e
        try:
            out = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ProviderError("Ollama returned malformed JSON") from e
        if not isinstance(out, dict):
            raise ProviderError("Ollama returned an unexpected payload")
        return out
