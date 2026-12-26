"""Everything that belongs to one person: voice, face, memories, conversation."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass

from tutor.application.conversation_orchestrator import ConversationOrchestrator
from tutor.application.grown_up import GrownUpLock
from tutor.application.memory_consolidator import MemoryConsolidator
from tutor.application.memory_manager import MemoryManager
from tutor.application.owner_identity import OwnerIdentity
from tutor.application.preferences import ProfilePreferences
from tutor.application.scene import SceneTracker
from tutor.application.settings_history import SettingsHistory
from tutor.application.turn_service import TurnService


@dataclass(frozen=True, slots=True)
class ProfileServices:
    profile_id: str
    owner_identity: OwnerIdentity | None
    preferences: ProfilePreferences
    grown_up: GrownUpLock
    settings_history: SettingsHistory
    scene: SceneTracker
    memory_manager: MemoryManager
    memory_consolidator: MemoryConsolidator
    conversation: ConversationOrchestrator
    turn_service: TurnService


class ProfileRegistry:
    """Builds a profile on first use and keeps it; models are shared, not built."""

    def __init__(self, build: Callable[[str], ProfileServices]) -> None:
        self._build = build
        self._lock = threading.Lock()
        self._profiles: dict[str, ProfileServices] = {}

    def get(self, profile_id: str) -> ProfileServices:
        with self._lock:
            profile = self._profiles.get(profile_id)
            if profile is None:
                profile = self._profiles[profile_id] = self._build(profile_id)
            return profile

    async def aclose(self) -> None:
        with self._lock:
            profiles = list(self._profiles.values())
        await asyncio.gather(
            *(profile.memory_consolidator.aclose() for profile in profiles),
            return_exceptions=True,
        )
