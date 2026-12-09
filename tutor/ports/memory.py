from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

MemoryKind = Literal["preference", "fact", "profile"]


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


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list[float]: ...


class MemoryRepository(Protocol):
    def list_memories(self) -> list[MemoryRecord]: ...

    def get_memory(self, memory_id: str) -> MemoryRecord | None: ...

    def save_memory(self, memory: MemoryRecord) -> None: ...

    def delete_memory(self, memory_id: str) -> bool: ...

    def clear_memories(self) -> None: ...
