"""
sonicai Narrative Solver
======================
Deterministic, constraint-based scene sequencer.

Constraints enforced (H-arc model):
  H1  Causal integrity: every `requires` / `enables` edge must reference an
      existing scene, and the ordering must respect them (topological).
  H2  Arc shape: the sequence must start in SETUP/RISING and end in
      FALLING/RESOLUTION.
  H3  Single climax: exactly one CLIMAX scene per narrative.
  H4  Intensity envelope: no scene may exceed the climax's intensity.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class SceneType(str, Enum):
    SETUP = "setup"
    RISING = "rising"
    CLIMAX = "climax"
    FALLING = "falling"
    RESOLUTION = "resolution"


_TYPE_ORDER = {
    SceneType.SETUP: 0,
    SceneType.RISING: 1,
    SceneType.CLIMAX: 2,
    SceneType.FALLING: 3,
    SceneType.RESOLUTION: 4,
}


class SolverError(Exception):
    """Raised when the graph admits no valid narrative ordering."""


@dataclass
class Scene:
    scene_id: str
    title: str
    scene_type: SceneType
    characters: list[str] = field(default_factory=list)
    location: str = ""
    intensity: float = 0.5
    requires: list[str] = field(default_factory=list)
    enables: list[str] = field(default_factory=list)
    prompt_hint: str = ""

    def __post_init__(self) -> None:
        self.intensity = max(0.0, min(1.0, float(self.intensity)))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["scene_type"] = self.scene_type.value
        return d


@dataclass
class NarrativeGraph:
    title: str = "Untitled"
    max_scenes: int = 12
    scenes: dict[str, Scene] = field(default_factory=dict)

    def add(self, scene: Scene) -> None:
        if scene.scene_id in self.scenes:
            raise SolverError(f"duplicate scene id: {scene.scene_id}")
        if len(self.scenes) >= self.max_scenes:
            raise SolverError(
                f"graph exceeds max_scenes={self.max_scenes}"
            )
        self.scenes[scene.scene_id] = scene

    def __len__(self) -> int:
        return len(self.scenes)


class NarrativeSolver:
    def __init__(self, graph: NarrativeGraph):
        self.graph = graph

    # ------------------------------------------------------------------ #
    # Public API

    def solve(self) -> list[Scene]:
        self._validate()
        order = self._toposort()
        self._check_arc(order)
        return order

    def to_json(self, ordered: list[Scene]) -> str:
        payload = {
            "title": self.graph.title,
            "scenes": [s.to_dict() for s in ordered],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------ #
    # Constraint checks

    def _validate(self) -> None:
        scenes = self.graph.scenes
        if not scenes:
            raise SolverError("graph has no scenes")

        for scene in scenes.values():
            for dep in scene.requires:
                if dep not in scenes:
                    raise SolverError(
                        f"scene '{scene.scene_id}' requires unknown scene '{dep}'"
                    )
            for nxt in scene.enables:
                if nxt not in scenes:
                    raise SolverError(
                        f"scene '{scene.scene_id}' enables unknown scene '{nxt}'"
                    )

        climaxes = [s for s in scenes.values() if s.scene_type == SceneType.CLIMAX]
        if len(climaxes) != 1:
            raise SolverError(
                f"H3 violated: expected exactly 1 climax, found {len(climaxes)}"
            )

    def _toposort(self) -> list[Scene]:
        scenes = self.graph.scenes
        indegree = {sid: 0 for sid in scenes}
        adjacency: dict[str, list[str]] = {sid: [] for sid in scenes}

        for scene in scenes.values():
            for dep in scene.requires:
                adjacency[dep].append(scene.scene_id)
                indegree[scene.scene_id] += 1
            for nxt in scene.enables:
                if scene.scene_id not in scenes[nxt].requires:
                    adjacency[scene.scene_id].append(nxt)
                    indegree[nxt] += 1

        heap: list[tuple[int, str]] = []
        for sid, deg in indegree.items():
            if deg == 0:
                heapq.heappush(heap, (_TYPE_ORDER[scenes[sid].scene_type], sid))

        ordered: list[Scene] = []
        while heap:
            _, sid = heapq.heappop(heap)
            ordered.append(scenes[sid])
            for nxt in adjacency[sid]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    heapq.heappush(
                        heap, (_TYPE_ORDER[scenes[nxt].scene_type], nxt)
                    )

        if len(ordered) != len(scenes):
            raise SolverError("causal cycle detected: no valid ordering exists")
        return ordered

    def _check_arc(self, ordered: list[Scene]) -> None:
        if not ordered:
            raise SolverError("nothing to order")

        first, last = ordered[0], ordered[-1]
        if first.scene_type not in (SceneType.SETUP, SceneType.RISING):
            raise SolverError(
                f"H2 violated: narrative must start in SETUP/RISING, "
                f"starts in {first.scene_type.value}"
            )
        if last.scene_type not in (SceneType.FALLING, SceneType.RESOLUTION):
            raise SolverError(
                f"H2 violated: narrative must end in FALLING/RESOLUTION, "
                f"ends in {last.scene_type.value}"
            )

        climax = next(s for s in ordered if s.scene_type == SceneType.CLIMAX)
        climax_pos = ordered.index(climax)
        for i, scene in enumerate(ordered):
            if i == climax_pos:
                continue
            if scene.intensity > climax.intensity:
                raise SolverError(
                    f"H4 violated: scene '{scene.scene_id}' intensity "
                    f"{scene.intensity} exceeds climax intensity "
                    f"{climax.intensity}"
                )
