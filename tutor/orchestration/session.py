"""Per-conversation agent sessions (the graph's checkpoint), kept in memory.

A session holds the stage-graph state and the scenario's simulated app data,
so a transfer or a top-up done in one voice turn is still true in the next.
Sessions live only in this process: they expire after ``ttl_seconds`` and at
most ``max_sessions`` are kept, oldest dropped first. Nothing is written to
disk.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class Session(Generic[T]):
    key: tuple[str, str]
    data: T
    created_at: float = field(default_factory=time.monotonic)
    touched_at: float = field(default_factory=time.monotonic)


class SessionStore(Generic[T]):
    def __init__(
        self,
        factory: Callable[[str], T],
        *,
        ttl_seconds: float = 3_600,
        max_sessions: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._factory = factory
        self._ttl_seconds = ttl_seconds
        self._max_sessions = max(1, max_sessions)
        self._clock = clock
        self._sessions: OrderedDict[tuple[str, str], Session[T]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, agent_id: str, conversation_id: str, *, fresh: bool) -> Session[T]:
        """The conversation's session; ``fresh`` starts a new one."""
        key = (agent_id, conversation_id)
        now = self._clock()
        with self._lock:
            self._expire(now)
            session = self._sessions.get(key)
            if session is None or fresh:
                session = Session(key, self._factory(agent_id), now, now)
                self._sessions[key] = session
            session.touched_at = now
            self._sessions.move_to_end(key)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return session

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _expire(self, now: float) -> None:
        expired = [
            key
            for key, session in self._sessions.items()
            if now - session.touched_at > self._ttl_seconds
        ]
        for key in expired:
            del self._sessions[key]
