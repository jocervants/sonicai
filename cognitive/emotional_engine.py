"""
sonicai Emotional Engine
======================
Tracks a continuous emotional state vector and maps narrative intensity
into it. Drives the solver's soft arc constraint and the LLM's tone.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

@dataclass
class EmotionVector:
    """Plutchik-style 8-dim emotion state, normalized to [0,1]."""

    joy: float = 0.0
    trust: float = 0.0
    fear: float = 0.0
    surprise: float = 0.0
    sadness: float = 0.0
    disgust: float = 0.0
    anger: float = 0.0
    anticipation: float = 0.0

    def magnitude(self) -> float:
        return sum(self.__dict__.values()) / 8.0

    def dominant(self) -> str:
        return max(self.__dict__.items(), key=lambda kv: kv[1])[0]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EmotionVector":
        return cls(**{k: d.get(k, 0.0) for k in cls.__dataclass_fields__})

class EmotionalEngine:
    """
    Stateful emotional trajectory. `step(intensity, valence)` advances the
    vector; `arc()` returns the intensity curve the solver should target.
    """

    def __init__(self, decay: float = 0.85, max_history: int = 10_000):
        self.state = EmotionVector()
        self.decay = decay
        self.max_history = max_history
        self._history: list[float] = []

    def step(self, intensity: float, valence: float = 0.0) -> EmotionVector:
        """
        intensity: 0..1 (arousal)
        valence:  -1..1 (negative..positive)
        """
        intensity = max(0.0, min(1.0, intensity))
        valence = max(-1.0, min(1.0, valence))

        # Decay existing state.
        for k in self.state.__dict__:
            setattr(self.state, k, getattr(self.state, k) * self.decay)

        # Arousal lifts high-energy emotions; valence picks polarity.
        if valence >= 0:
            self.state.joy += intensity * valence
            self.state.trust += intensity * valence * 0.5
            self.state.anticipation += intensity * 0.3
        else:
            self.state.sadness += intensity * abs(valence)
            self.state.fear += intensity * abs(valence) * 0.6
            self.state.anger += intensity * abs(valence) * 0.4

        self._clamp()
        self._history.append(intensity)
        if len(self._history) > self.max_history:
            del self._history[: len(self._history) - self.max_history]
        return self.state

    def arc(self) -> list[float]:
        """Intensity curve seen so far — feeds solver's target_arc."""
        return list(self._history)

    def reset(self) -> None:
        self.state = EmotionVector()
        self._history.clear()

    def _clamp(self) -> None:
        for k in self.state.__dict__:
            setattr(self.state, k, max(0.0, min(1.0, getattr(self.state, k))))
