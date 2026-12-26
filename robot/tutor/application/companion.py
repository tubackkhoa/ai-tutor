"""Everything that belongs to the robot's one owner: voice, memories, conversation."""

from __future__ import annotations

from dataclasses import dataclass

from tutor.application.conversation_orchestrator import ConversationOrchestrator
from tutor.application.memory_consolidator import MemoryConsolidator
from tutor.application.memory_manager import MemoryManager
from tutor.application.owner_identity import OwnerIdentity
from tutor.application.scene import SceneTracker
from tutor.application.turn_service import TurnService


@dataclass(frozen=True, slots=True)
class Companion:
    owner_identity: OwnerIdentity | None
    scene: SceneTracker
    memory_manager: MemoryManager
    memory_consolidator: MemoryConsolidator
    conversation: ConversationOrchestrator
    turn_service: TurnService
