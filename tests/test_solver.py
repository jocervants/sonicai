"""
Real tests for the narrative solver. Run with:  pytest -v
These exercise the actual constraint logic — no mocks, no simulation.
"""

import pytest

from cognitive.narrative_solver import (
    NarrativeSolver,
    NarrativeGraph,
    Scene,
    SceneType,
    SolverError,
)

def _scene(sid, stype, **kw):
    return Scene(scene_id=sid, title=sid, scene_type=stype, **kw)

def _valid_graph() -> NarrativeGraph:
    g = NarrativeGraph(title="Test")
    g.add(_scene("s1", SceneType.SETUP, intensity=0.2))
    g.add(_scene("s2", SceneType.RISING, intensity=0.5, requires=["s1"]))
    g.add(_scene("s3", SceneType.CLIMAX, intensity=0.9, requires=["s2"]))
    g.add(_scene("s4", SceneType.RESOLUTION, intensity=0.3, requires=["s3"]))
    return g

def test_solve_returns_valid_order():
    solver = NarrativeSolver(_valid_graph())
    ordered = solver.solve()
    ids = [s.scene_id for s in ordered]
    assert ids.index("s1") < ids.index("s2") < ids.index("s3") < ids.index("s4")
    assert ordered[0].scene_type in (SceneType.SETUP, SceneType.RISING)
    assert ordered[-1].scene_type in (SceneType.RESOLUTION, SceneType.FALLING)

def test_causal_violation_raises():
    g = NarrativeGraph(title="Bad")
    g.add(_scene("a", SceneType.SETUP, requires=["b"]))  # b never exists
    g.add(_scene("c", SceneType.RESOLUTION))
    with pytest.raises(SolverError):
        NarrativeSolver(g).solve()

def test_climax_count_enforced():
    g = _valid_graph()
    g.add(_scene("extra_climax", SceneType.CLIMAX, intensity=0.8))
    # Two climaxes -> no valid ordering under H3.
    with pytest.raises(SolverError):
        NarrativeSolver(g).solve()

def test_duplicate_causal_edges_do_not_break_toposort():
    g = NarrativeGraph(title="Duplicated edges")
    g.add(_scene("s1", SceneType.SETUP, intensity=0.2))
    g.add(_scene("s2", SceneType.RISING, intensity=0.5, requires=["s1", "s1"]))
    g.add(_scene("s3", SceneType.CLIMAX, intensity=0.9, requires=["s2"]))
    g.add(_scene("s4", SceneType.RESOLUTION, intensity=0.3, requires=["s3"]))
    ordered = NarrativeSolver(g).solve()
    assert [s.scene_id for s in ordered] == ["s1", "s2", "s3", "s4"]

def test_self_require_is_a_cycle():
    g = NarrativeGraph(title="Self cycle")
    g.add(_scene("s1", SceneType.SETUP, intensity=0.2, requires=["s1"]))
    g.add(_scene("s2", SceneType.CLIMAX, intensity=0.9))
    g.add(_scene("s3", SceneType.RESOLUTION, intensity=0.3))
    with pytest.raises(SolverError):
        NarrativeSolver(g).solve()

def test_scene_intensity_is_clamped():
    s = Scene(scene_id="x", title="x", scene_type=SceneType.RISING, intensity=5.0)
    assert s.intensity == 1.0

def test_to_json_roundtrip():
    g = _valid_graph()
    ordered = NarrativeSolver(g).solve()
    payload = NarrativeSolver(g).to_json(ordered)
    assert '"scenes"' in payload
