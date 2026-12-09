"""
Tests for the API hardening added after the technical audit:
optional API-key auth and per-IP rate limiting.
"""

import pytest
from fastapi.testclient import TestClient

from api.main import _RATE_BUCKET, app


@pytest.fixture()
def client():
    _RATE_BUCKET.clear()
    return TestClient(app)


def _solve_payload():
    return {
        "title": "t",
        "scenes": [
            {"scene_id": "s1", "title": "s1", "scene_type": "setup", "intensity": 0.2},
            {"scene_id": "s2", "title": "s2", "scene_type": "climax",
             "intensity": 0.9, "requires": ["s1"]},
            {"scene_id": "s3", "title": "s3", "scene_type": "resolution",
             "intensity": 0.3, "requires": ["s2"]},
        ],
    }


def test_open_access_when_no_api_key_configured(client, monkeypatch):
    monkeypatch.delenv("SONICAI_API_KEY", raising=False)
    assert client.post("/solve", json=_solve_payload()).status_code == 200


def test_auth_required_when_api_key_configured(client, monkeypatch):
    monkeypatch.setenv("SONICAI_API_KEY", "secreto123")
    assert client.post("/solve", json=_solve_payload()).status_code == 401
    r = client.post(
        "/solve",
        json=_solve_payload(),
        headers={"X-API-Key": "secreto123"},
    )
    assert r.status_code == 200


def test_wrong_api_key_rejected(client, monkeypatch):
    monkeypatch.setenv("SONICAI_API_KEY", "secreto123")
    r = client.post(
        "/solve",
        json=_solve_payload(),
        headers={"X-API-Key": "incorrecta"},
    )
    assert r.status_code == 401


def test_health_stays_open(client, monkeypatch):
    monkeypatch.setenv("SONICAI_API_KEY", "secreto123")
    assert client.get("/health").status_code == 200


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setenv("SONICAI_RATE_LIMIT", "3")
    codes = [client.get("/health").status_code for _ in range(5)]
    assert 429 in codes
    assert codes[:3] == [200, 200, 200]


def test_rate_limit_is_per_ip(client, monkeypatch):
    monkeypatch.setenv("SONICAI_RATE_LIMIT", "2")
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 429
