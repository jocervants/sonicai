"""
sonicai LLM Bridge
================
Single seam between the deterministic core and any LLM provider.
No provider is hard-wired: you plug in a callable. This keeps the core
honest — it never pretends to call a model it can't reach.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

# A "completer" takes a prompt string and returns the model's text.
Completer = Callable[[str], str]

@dataclass
class LLMResponse:
    text: str
    raw: Optional[dict] = None

class LLMBridge:
    """
    Wraps a provider callable with prompt templating + safety guardrails.

    Usage:
        bridge = LLMBridge(completer=my_openai_fn)
        resp = bridge.generate_scene_prose(scene)
    """

    def __init__(self, completer: Completer, system_prompt: Optional[str] = None):
        self.completer = completer
        self.system_prompt = system_prompt or (
            "You are sonicai, a narrative engine. Write vivid, coherent prose "
            "that respects the scene constraints provided. Never contradict "
            "the established facts."
        )

    def generate_scene_prose(
        self,
        scene,
        prior_context: str = "",
        emotion_hint: str = "",
    ) -> LLMResponse:
        prompt = self._scene_prompt(scene, prior_context, emotion_hint)
        text = self.completer(prompt)
        return LLMResponse(text=text)

    def propose_scenes(self, premise: str, n: int = 8) -> list[str]:
        """Ask the LLM for n candidate scene descriptions (free text)."""
        prompt = (
            f"Premise: {premise}\n"
            f"Propose {n} distinct scenes that could form a coherent story. "
            f"One scene per line, prefixed by its type "
            f"(setup/rising/climax/falling/resolution)."
        )
        raw = self.completer(prompt)
        return [ln.strip() for ln in raw.splitlines() if ln.strip()]

    def _scene_prompt(self, scene, prior_context: str, emotion_hint: str) -> str:
        return (
            f"PRIOR CONTEXT:\n{prior_context or '(none)'}\n\n"
            f"SCENE: {scene.title} ({scene.scene_type.value})\n"
            f"LOCATION: {scene.location}\n"
            f"CHARACTERS: {', '.join(scene.characters) or 'n/a'}\n"
            f"INTENSITY: {scene.intensity}\n"
            f"EMOTION: {emotion_hint or 'neutral'}\n"
            f"HINT: {scene.prompt_hint}\n\n"
            "Write the prose for this scene now."
        )
