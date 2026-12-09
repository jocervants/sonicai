"""
Tests for the local model provider (Ollama contract, simulated).
No real inference is exercised here — only the HTTP contract, routing,
and error handling, using an injected opener.
"""

import io
import json

import pytest
from fastapi.testclient import TestClient

from api.main import _RATE_BUCKET, app
from cognitive.providers import (
    CATALOG,
    OllamaCompleter,
    ProviderError,
    route_model,
)


def _fake_ollama(responses):
    """Build an opener that answers Ollama paths from a dict."""
    def opener(request, timeout=None):
        url = request.full_url
        path = "/" + url.split("/", 3)[-1]
        if path not in responses:
            raise AssertionError(f"unexpected path: {path}")
        body = responses[path]
        if isinstance(body, Exception):
            raise body
        return io.BytesIO(json.dumps(body).encode("utf-8"))
    return opener


@pytest.fixture()
def client():
    _RATE_BUCKET.clear()
    return TestClient(app)


def _completer(responses, **kw):
    return OllamaCompleter(opener=_fake_ollama(responses), **kw)


# ---------------------------------------------------------------- #
# route_model

def test_route_model_prefers_role_match():
    installed = [
        "hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M",
        "hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF:Q4_K_M",
    ]
    assert route_model(installed, "creative") == \
        "hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF:Q4_K_M"
    assert route_model(installed, "code") == \
        "hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M"


def test_route_model_strips_latest_suffix():
    installed = ["hf.co/unsloth/qwen3-8b-gguf:ud-q4_k_xl:latest"]
    assert route_model(installed, "analysis") == installed[0]


def test_route_model_falls_back_to_any_installed():
    installed = ["some-random-model:8b"]
    assert route_model(installed, "creative") == "some-random-model:8b"
    assert route_model([], "creative") is None


def test_catalog_roles_are_known():
    assert {role for _, _, role in CATALOG} <= {"general", "reasoning", "analysis", "code"}


# ---------------------------------------------------------------- #
# OllamaCompleter HTTP contract (simulated)

def test_chat_returns_content():
    comp = _completer({
        "/api/chat": {"message": {"role": "assistant", "content": "prosa"} , "done": True},
    }, model="m1")
    assert comp("hola") == "prosa"


def test_chat_sends_system_and_user_messages():
    seen = {}

    def opener(request, timeout=None):
        seen["payload"] = json.loads(request.data.decode("utf-8"))
        return io.BytesIO(json.dumps(
            {"message": {"content": "ok"}}).encode("utf-8"))

    comp = OllamaCompleter(opener=opener, model="m1",
                           system="sistema de prueba")
    comp("prompt de prueba")
    msgs = seen["payload"]["messages"]
    assert msgs[0] == {"role": "system", "content": "sistema de prueba"}
    assert msgs[1] == {"role": "user", "content": "prompt de prueba"}
    assert seen["payload"]["stream"] is False


def test_chat_empty_content_raises():
    comp = _completer({"/api/chat": {"message": {"content": "  "}}}, model="m1")
    with pytest.raises(ProviderError):
        comp("hola")


def test_unreachable_ollama_raises_clear_error():
    comp = OllamaCompleter(
        opener=lambda req, timeout=None: (_ for _ in ()).throw(OSError("refused")),
        model="m1",
    )
    with pytest.raises(ProviderError, match="not reachable"):
        comp("hola")


def test_http_error_maps_to_provider_error():
    import urllib.error
    comp = OllamaCompleter(
        opener=lambda req, timeout=None: (_ for _ in ()).throw(
            urllib.error.HTTPError(req.full_url, 500, "boom", {}, io.BytesIO(b""))),
        model="m1",
    )
    with pytest.raises(ProviderError, match="500"):
        comp("hola")


def test_malformed_json_raises():
    def opener(request, timeout=None):
        return io.BytesIO(b"not json{")
    comp = OllamaCompleter(opener=opener, model="m1")
    with pytest.raises(ProviderError, match="malformed"):
        comp("hola")


def test_auto_model_routes_from_real_inventory():
    comp = _completer({
        "/api/tags": {"models": [
            {"name": "qwen2.5-coder:7b"},
            {"name": "hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF:Q4_K_M"},
        ]},
        "/api/chat": {"message": {"content": "ok"}},
    })
    assert comp("hola") == "ok"


def test_auto_model_with_empty_inventory_raises():
    comp = _completer({"/api/tags": {"models": []}})
    with pytest.raises(ProviderError, match="no models installed"):
        comp("hola")


# ---------------------------------------------------------------- #
# API endpoints

def test_models_endpoint_with_simulated_inventory(client, monkeypatch):
    comp = _completer({"/api/tags": {"models": [
        {"name": "hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF:Q4_K_M"},
    ]}})
    monkeypatch.setattr("api.main.ollama", comp)
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert body["error"] is None
    flagged = [c for c in body["catalog"] if c["installed"]]
    assert len(flagged) == 1
    assert "abliterated" in flagged[0]["ref"]


def test_models_endpoint_when_ollama_down(client, monkeypatch):
    comp = OllamaCompleter(
        opener=lambda req, timeout=None: (_ for _ in ()).throw(OSError("refused")))
    monkeypatch.setattr("api.main.ollama", comp)
    r = client.get("/models")
    assert r.status_code == 200
    assert r.json()["error"] is not None
    assert all(c["installed"] is False for c in r.json()["catalog"])


def test_generate_endpoint(client, monkeypatch):
    comp = OllamaCompleter(opener=_fake_ollama({
        "/api/tags": {"models": [{"name": "llama3.1:8b"}]},
        "/api/chat": {"message": {"content": "texto generado"}},
    }))
    monkeypatch.setattr("api.main.ollama", comp)
    r = client.post("/generate", json={"prompt": "escribe algo"})
    assert r.status_code == 200
    assert r.json() == {"model": "llama3.1:8b", "text": "texto generado"}


def test_generate_endpoint_503_when_down(client, monkeypatch):
    comp = OllamaCompleter(
        opener=lambda req, timeout=None: (_ for _ in ()).throw(OSError("refused")))
    monkeypatch.setattr("api.main.ollama", comp)
    r = client.post("/generate", json={"prompt": "x"})
    assert r.status_code == 503


def _scene_payload():
    return {
        "title": "t",
        "scenes": [
            {"scene_id": "s1", "title": "Inicio", "scene_type": "setup",
             "intensity": 0.2, "prompt_hint": "Wei despierta."},
            {"scene_id": "s2", "title": "Clímax", "scene_type": "climax",
             "intensity": 0.9, "requires": ["s1"]},
            {"scene_id": "s3", "title": "Cierre", "scene_type": "resolution",
             "intensity": 0.3, "requires": ["s2"]},
        ],
    }


def test_scene_prose_endpoint_solves_then_writes(client, monkeypatch):
    comp = OllamaCompleter(opener=_fake_ollama({
        "/api/tags": {"models": [{"name": "llama3.1:8b"}]},
        "/api/chat": {"message": {"content": "Era la primera escena..."}},
    }))
    monkeypatch.setattr("api.main.ollama", comp)
    r = client.post("/scene-prose", json=_scene_payload())
    assert r.status_code == 200
    body = r.json()
    assert body["order"] == ["s1", "s2", "s3"]
    assert body["prose"] == "Era la primera escena..."


def test_scene_prose_endpoint_422_on_invalid_graph(client):
    r = client.post("/scene-prose", json={"title": "t", "scenes": []})
    assert r.status_code == 422
