from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class BehaviorCapability(str, Enum):
    SAFETY = "safety"
    SESSION = "session"
    PERCEPTION = "perception"
    LANGUAGE = "language"
    MEMORY = "memory"
    EXPRESSION = "expression"
    EXTENSION = "extension"


class BehaviorMode(str, Enum):
    CONVERSATION = "conversation"
    SAFETY = "safety"
    PERCEPTION = "perception"
    LEARNING = "learning"
    MEMORY_CONTROL = "memory_control"


class ScreenExpression(str, Enum):
    NEUTRAL = "neutral"
    WARM = "warm"
    PLAYFUL = "playful"
    ENCOURAGING = "encouraging"
    EMPATHETIC = "empathetic"
    CAUTIOUS = "cautious"


@dataclass(frozen=True, slots=True)
class BehaviorDecision:
    mode: BehaviorMode
    primary_capability: BehaviorCapability
    active_capabilities: tuple[BehaviorCapability, ...]
    response_language: str
    screen_expression: ScreenExpression
    memory_retrieval_allowed: bool
    memory_storage_allowed: bool
    extensions_allowed: bool
    synergy_enabled: bool
    guidance: str
    reason: str
    # They want to know something, or to practise it.
    learning: bool = False
    practice: bool = False
    # Child-safety flow result for this turn (tutor/domain/child_safety.py).
    safety_action: str = "allow"
    safety_category: str = "none"

    @property
    def safety_flagged(self) -> bool:
        return self.safety_action != "allow"
