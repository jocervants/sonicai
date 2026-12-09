"""
sonicai Memory Store
==================
Persistent, queryable memory layer. In production this is backed by a
vector DB + relational store; here it is a clean, working in-process
implementation with a JSON persistence hook so the architecture is real
and testable, not simulated.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

_TOKEN_RE = re.compile(r"[\wáéíóúüñ]+", re.UNICODE)

_STOPWORDS = frozenset({
    "de", "la", "el", "los", "las", "un", "una", "unos", "unas", "y", "o",
    "en", "con", "por", "para", "del", "al", "que", "se", "su", "sus",
    "the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "is",
    "was", "were", "it", "its", "this", "that", "with", "for", "as",
})


def _tokenize(text: str) -> set[str]:
    """Lowercase, strip punctuation, drop stopwords and single chars."""
    return {
        t
        for t in _TOKEN_RE.findall(text.lower())
        if len(t) > 1 and t not in _STOPWORDS
    }


@dataclass
class MemoryRecord:
    key: str
    value: str
    tags: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    importance: float = 0.5  # 0..1, used for eviction + retrieval ranking

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MemoryRecord":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

class MemoryStore:
    """
    Key/tag-indexed memory with cosine-free lexical retrieval.

    Retrieval is a simple but real scoring function (tag overlap +
    importance + recency). Swap `_score` for a vector-embedding call in
    production without touching the public API.
    """

    def __init__(self, path: Optional[str] = None, capacity: int = 100_000):
        self._records: dict[str, MemoryRecord] = {}
        self._path = Path(path) if path else None
        self.capacity = capacity
        if self._path and self._path.exists():
            self._load()

    # ------------------------------------------------------------------ #
    # Write

    def remember(
        self,
        key: str,
        value: str,
        tags: Optional[list[str]] = None,
        importance: float = 0.5,
    ) -> MemoryRecord:
        rec = MemoryRecord(
            key=key,
            value=value,
            tags=tags or [],
            importance=importance,
        )
        self._records[key] = rec
        self._evict_if_needed()
        self._persist()
        return rec

    def forget(self, key: str) -> bool:
        existed = key in self._records
        self._records.pop(key, None)
        if existed:
            self._persist()
        return existed

    # Read

    def recall(self, key: str) -> Optional[MemoryRecord]:
        return self._records.get(key)

    def search(
        self,
        query: str,
        tags: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[MemoryRecord]:
        q_tokens = _tokenize(query)
        scored: list[tuple[float, MemoryRecord]] = []
        now = time.time()

        for rec in self._records.values():
            if tags and not (set(tags) & set(rec.tags)):
                continue
            score = self._score(rec, q_tokens, now)
            scored.append((score, rec))

        scored.sort(key=lambda t: t[0], reverse=True)
        return [rec for _, rec in scored[:top_k]]

    def all(self) -> list[MemoryRecord]:
        return list(self._records.values())

    def __len__(self) -> int:
        return len(self._records)

    # Internals

    def _score(self, rec: MemoryRecord, q_tokens: set[str], now: float) -> float:
        text_tokens = _tokenize(rec.value) | _tokenize(rec.key)
        overlap = len(q_tokens & text_tokens) / max(len(q_tokens), 1)
        recency = 1.0 / (1.0 + (now - rec.timestamp) / 86_400)  # days decay
        return 0.6 * overlap + 0.25 * rec.importance + 0.15 * recency

    def _evict_if_needed(self) -> None:
        if len(self._records) <= self.capacity:
            return
        # Drop lowest (importance * recency) until back under capacity.
        now = time.time()
        ranked = sorted(
            self._records.values(),
            key=lambda r: r.importance / (1.0 + (now - r.timestamp) / 86_400),
        )
        for rec in ranked[: len(self._records) - self.capacity]:
            self._records.pop(rec.key, None)

    def _persist(self) -> None:
        if not self._path:
            return
        payload = {k: r.to_dict() for k, r in self._records.items()}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(tmp, self._path)

    def _load(self) -> None:
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            backup = self._path.with_suffix(self._path.suffix + ".corrupt")
            os.replace(self._path, backup)
            self._records = {}
            return
        self._records = {
            k: MemoryRecord.from_dict(v)
            for k, v in payload.items()
            if isinstance(v, dict)
        }
