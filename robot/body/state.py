"""What the phone shows about the robot. Kept in memory only."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

MESSAGES_KEPT = 40


@dataclass(slots=True)
class RobotState:
    phase: str = "idle"
    microphone: bool = False
    # The next thing said becomes a sample of the owner's voice.
    enrolling: bool = False
    speaking: bool = False
    volume: float = 1.0
    # One line for the user: what went wrong, or what to do now.
    notice: str = ""
    voice_samples: int = 0
    voice_outdated: bool = False
    pairing: bool = False
    messages: deque[dict[str, str]] = field(
        default_factory=lambda: deque(maxlen=MESSAGES_KEPT)
    )
    _watchers: set[asyncio.Event] = field(default_factory=set)

    def update(self, **changes: Any) -> None:
        changed = {k: v for k, v in changes.items() if getattr(self, k) != v}
        for name, value in changed.items():
            setattr(self, name, value)
        if changed:
            self.tell()

    def said(self, role: Literal["user", "dora"], text: str) -> None:
        self.messages.append({"role": role, "text": text})
        self.tell()

    def forget_messages(self) -> None:
        self.messages.clear()
        self.tell()

    def snapshot(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "microphone": self.microphone,
            "enrolling": self.enrolling,
            "speaking": self.speaking,
            "volume": self.volume,
            "notice": self.notice,
            "voice_samples": self.voice_samples,
            "voice_outdated": self.voice_outdated,
            "pairing": self.pairing,
            "messages": list(self.messages),
        }

    async def changes(self) -> AsyncIterator[dict[str, object]]:
        """The state now, then again after every change."""
        changed = asyncio.Event()
        self._watchers.add(changed)
        try:
            while True:
                changed.clear()
                yield self.snapshot()
                await changed.wait()
        finally:
            self._watchers.discard(changed)

    def tell(self) -> None:
        for watcher in self._watchers:
            watcher.set()
