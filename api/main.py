"""
sonicai API
=========
FastAPI service exposing the solver, memory, and emotion engine.
Run:  uvicorn api.main:app --reload
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from cognitive import (
    NarrativeSolver,
    NarrativeGraph,
    Scene,
    SceneType,
    MemoryStore,
    EmotionalEngine,
)

app = FastAPI(title="sonicai", version="0.1.0")

# Shared singletons (swap for DI / DB in production).
memory = MemoryStore(path="data/memory.json")
emotion = EmotionalEngine()


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforced only when SONICAI_API_KEY is set; open access otherwise."""
    expected = os.environ.get("SONICAI_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


_RATE_BUCKET: dict[str, deque[float]] = defaultdict(deque)


def _rate_limit_per_min() -> int:
    return int(os.environ.get("SONICAI_RATE_LIMIT", "120"))


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = _RATE_BUCKET[client_ip]
    while bucket and bucket[0] < now - 60.0:
        bucket.popleft()
    if len(bucket) >= _rate_limit_per_min():
        return JSONResponse(
            status_code=429, content={"detail": "rate limit exceeded"}
        )
    bucket.append(now)
    if len(_RATE_BUCKET) > 10_000:
        stale = [ip for ip, q in _RATE_BUCKET.items() if not q]
        for ip in stale:
            _RATE_BUCKET.pop(ip, None)
    return await call_next(request)

# --------------------------------------------------------------------------- #
# Schemas

class SceneIn(BaseModel):
    scene_id: str
    title: str
    scene_type: SceneType
    characters: list[str] = []
    location: str = ""
    intensity: float = Field(0.5, ge=0.0, le=1.0)
    requires: list[str] = []
    enables: list[str] = []
    prompt_hint: str = ""

class SolveIn(BaseModel):
    title: str = "Untitled"
    scenes: list[SceneIn]
    max_scenes: int = 12

class RememberIn(BaseModel):
    key: str
    value: str
    tags: list[str] = []
    importance: float = Field(0.5, ge=0.0, le=1.0)

# Routes

@app.get("/health")
def health():
    return {"status": "ok", "service": "sonicai", "version": "0.1.0"}

@app.post("/solve", dependencies=[Depends(require_api_key)])
def solve(payload: SolveIn):
    graph = NarrativeGraph(title=payload.title, max_scenes=payload.max_scenes)
    for s in payload.scenes:
        graph.add(Scene(**s.model_dump()))
    solver = NarrativeSolver(graph)
    try:
        ordered = solver.solve()
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {
        "title": payload.title,
        "scenes": [s.to_dict() for s in ordered],
    }

@app.post("/remember", dependencies=[Depends(require_api_key)])
def remember(payload: RememberIn):
    rec = memory.remember(
        payload.key, payload.value, payload.tags, payload.importance
    )
    return rec.to_dict()

@app.get("/recall/{key}")
def recall(key: str):
    rec = memory.recall(key)
    if not rec:
        raise HTTPException(status_code=404, detail="not found")
    return rec.to_dict()

@app.get("/search")
def search(q: str, top_k: int = 5):
    return [r.to_dict() for r in memory.search(q, top_k=top_k)]

@app.post("/emotion/step", dependencies=[Depends(require_api_key)])
def emotion_step(intensity: float, valence: float = 0.0):
    state = emotion.step(intensity, valence)
    return {"state": state.to_dict(), "arc": emotion.arc()}
