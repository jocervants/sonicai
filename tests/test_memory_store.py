"""
Regression tests from the sonicai technical audit.
Covers persistence robustness, retrieval ranking, and emotion dynamics.
"""

import json

import pytest

from cognitive.emotional_engine import EmotionalEngine
from cognitive.memory_store import MemoryRecord, MemoryStore


def test_remember_recall_roundtrip(tmp_path):
    store = MemoryStore(path=str(tmp_path / "mem.json"))
    store.remember("k1", "el dragon guarda la mazmorra", tags=["fantasia"], importance=0.9)
    rec = store.recall("k1")
    assert rec is not None
    assert rec.value == "el dragon guarda la mazmorra"
    assert rec.tags == ["fantasia"]


def test_persistence_reload(tmp_path):
    p = tmp_path / "mem.json"
    store = MemoryStore(path=str(p))
    store.remember("k1", "valor persistente")
    reloaded = MemoryStore(path=str(p))
    assert reloaded.recall("k1").value == "valor persistente"


def test_persist_leaves_no_temp_file(tmp_path):
    p = tmp_path / "mem.json"
    store = MemoryStore(path=str(p))
    store.remember("k1", "atomico")
    assert p.exists()
    assert not (tmp_path / "mem.json.tmp").exists()
    json.loads(p.read_text(encoding="utf-8"))


def test_corrupt_file_is_backed_up_not_fatal(tmp_path):
    p = tmp_path / "mem.json"
    p.write_text("{corrupto!!", encoding="utf-8")
    store = MemoryStore(path=str(p))
    assert len(store) == 0
    assert (tmp_path / "mem.json.corrupt").exists()
    store.remember("k1", "recuperado")
    assert store.recall("k1").value == "recuperado"


def test_from_dict_ignores_unknown_fields():
    rec = MemoryRecord.from_dict(
        {"key": "k", "value": "v", "campo_futuro": 123}
    )
    assert rec.key == "k"
    assert rec.value == "v"


def test_from_dict_tolerates_missing_optional_fields():
    rec = MemoryRecord.from_dict({"key": "k", "value": "v"})
    assert rec.tags == []
    assert rec.importance == 0.5


def test_search_prefers_topic_overlap(tmp_path):
    store = MemoryStore(path=str(tmp_path / "mem.json"))
    store.remember("a", "dragon mazmorra espada fuego", importance=0.1)
    store.remember("b", "detective ciudad lluvia crimen", importance=1.0)
    hits = store.search("dragon mazmorra")
    assert hits[0].key == "a"


def test_search_empty_query_returns_by_importance(tmp_path):
    store = MemoryStore(path=str(tmp_path / "mem.json"))
    store.remember("bajo", "x", importance=0.1)
    store.remember("alto", "y", importance=0.9)
    hits = store.search("", top_k=1)
    assert hits[0].key == "alto"


def test_emotion_history_is_capped():
    eng = EmotionalEngine(decay=0.5, max_history=100)
    for _ in range(500):
        eng.step(0.5, 0.1)
    assert len(eng._history) == 100
    assert eng.arc()[0] == 0.5


def test_emotion_decay_half_life():
    eng = EmotionalEngine(decay=0.85)
    eng.step(1.0, 1.0)
    steps = 0
    while eng.state.joy > 0.5 and steps < 100:
        eng.step(0.0, 0.0)
        steps += 1
    assert steps == 5


def test_negative_valence_drives_negative_emotions():
    eng = EmotionalEngine()
    for _ in range(5):
        eng.step(0.8, -0.6)
    assert eng.state.dominant() in ("sadness", "fear", "anger")
    assert eng.state.joy == 0.0
