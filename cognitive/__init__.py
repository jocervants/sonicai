"""sonicai cognitive core: solver, memory, emotion, LLM bridge."""

from .narrative_solver import (
    NarrativeGraph,
    NarrativeSolver,
    Scene,
    SceneType,
    SolverError,
)
from .memory_store import MemoryRecord, MemoryStore
from .emotional_engine import EmotionalEngine, EmotionVector
from .llm_bridge import Completer, LLMBridge, LLMBridgeError, LLMResponse
from .providers import CATALOG, OllamaCompleter, ProviderError, route_model

__all__ = [
    "NarrativeGraph",
    "NarrativeSolver",
    "Scene",
    "SceneType",
    "SolverError",
    "MemoryRecord",
    "MemoryStore",
    "EmotionalEngine",
    "EmotionVector",
    "Completer",
    "LLMBridge",
    "LLMBridgeError",
    "LLMResponse",
    "CATALOG",
    "OllamaCompleter",
    "ProviderError",
    "route_model",
]
