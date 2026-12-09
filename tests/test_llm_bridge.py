"""
Tests for LLM bridge hardening: retries and output validation.
"""

import pytest

from cognitive.llm_bridge import LLMBridge, LLMBridgeError
from cognitive.narrative_solver import Scene, SceneType


def _scene():
    return Scene(
        scene_id="s1", title="t", scene_type=SceneType.SETUP, prompt_hint="h"
    )


def test_success_returns_response():
    bridge = LLMBridge(completer=lambda p: "prosa generada")
    resp = bridge.generate_scene_prose(_scene())
    assert resp.text == "prosa generada"


def test_retries_then_succeeds():
    calls = {"n": 0}

    def flaky(prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("timeout simulado")
        return "prosa tras reintento"

    bridge = LLMBridge(completer=flaky, max_retries=2, retry_delay=0.0)
    assert bridge.generate_scene_prose(_scene()).text == "prosa tras reintento"
    assert calls["n"] == 2


def test_raises_after_exhausted_retries():
    def always_fails(prompt):
        raise RuntimeError("caída permanente")

    bridge = LLMBridge(completer=always_fails, max_retries=1, retry_delay=0.0)
    with pytest.raises(LLMBridgeError):
        bridge.generate_scene_prose(_scene())


def test_rejects_empty_output():
    bridge = LLMBridge(completer=lambda p: "   \n  ", max_retries=0)
    with pytest.raises(LLMBridgeError):
        bridge.generate_scene_prose(_scene())


def test_rejects_non_string_output():
    bridge = LLMBridge(completer=lambda p: None, max_retries=0)
    with pytest.raises(LLMBridgeError):
        bridge.generate_scene_prose(_scene())


def test_propose_scenes_parses_lines():
    def completer(prompt):
        return "setup: inicio\n\nrising: conflicto\n"

    bridge = LLMBridge(completer=completer)
    lines = bridge.propose_scenes("premisa", n=2)
    assert lines == ["setup: inicio", "rising: conflicto"]
