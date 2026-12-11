from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

# Hindsight-style memory networks, adapted for a child companion:
# - profile / preference / fact: what DORA knows about the user;
# - episode: a notable shared moment or learning progress (expires);
# - summary: the single reflected profile synthesized from the others.
MemoryKind = Literal["preference", "fact", "profile", "episode", "summary"]
RETAINABLE_KINDS: frozenset[str] = frozenset(
    {"preference", "fact", "profile", "episode"}
)


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    id: str
    kind: MemoryKind
    text: str
    normalized_text: str
    embedding: list[float]
    importance: float
    source: str
    created_at: datetime
    updated_at: datetime
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    """A memory proposed by extraction, not yet filtered or stored."""

    kind: MemoryKind
    text: str
    importance: float


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list[float]: ...


class MemoryRepository(Protocol):
    def list_memories(self) -> list[MemoryRecord]: ...

    def get_memory(self, memory_id: str) -> MemoryRecord | None: ...

    def save_memory(self, memory: MemoryRecord) -> None: ...

    def delete_memory(self, memory_id: str) -> bool: ...

    def clear_memories(self) -> None: ...
