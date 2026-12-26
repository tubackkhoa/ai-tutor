from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

# Hindsight-style memory networks, adapted for a child companion:
# - profile / preference / fact: what DORA knows about the user;
# - object: where a thing is, or who has it (replaced when it moves);
# - event: something that happened or is planned, with its date when known;
# - episode: a notable shared moment or learning progress (expires);
# - summary: the single reflected profile synthesized from the others.
MemoryKind = Literal[
    "preference", "fact", "profile", "object", "event", "episode", "summary"
]
RETAINABLE_KINDS: frozenset[str] = frozenset(
    {"preference", "fact", "profile", "object", "event", "episode"}
)

# Rows from before the model was stored were all made by this one.
LEGACY_EMBEDDING = "hashing-384"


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
    # People, things and places in the memory plus other words for them. They
    # link memories to each other and match questions phrased differently.
    entities: tuple[str, ...] = ()
    event_at: datetime | None = None
    # Who may hear it from DORA; None (never classified) counts as private.
    share: Literal["open", "ask", "private"] | None = None
    # The model that made ``embedding``.
    embedding_model: str = LEGACY_EMBEDDING


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    """A memory proposed by extraction, not yet filtered or stored."""

    kind: MemoryKind
    text: str
    importance: float
    entities: tuple[str, ...] = ()
    event_at: datetime | None = None
    # Ids of stored memories this one makes out of date.
    replaces: tuple[str, ...] = ()
    share: Literal["open", "ask", "private"] = "private"


class EmbeddingProvider(Protocol):
    # Stored with every vector: vectors of different models cannot be compared.
    model_id: str
    # A similarity below this says nothing with this model.
    min_similarity: float
    # True when it knows that "thú cưng" and "con mèo" belong together.
    knows_meaning: bool

    def embed(self, text: str) -> list[float]:
        """The vector of a memory, to store."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """The vector of what was said, to search with."""
        ...


class MemoryRepository(Protocol):
    def save_embedding(self, memory: MemoryRecord) -> None:
        """Store only the vector, unless the text was edited meanwhile."""
        ...

    def list_memories(self) -> list[MemoryRecord]: ...

    def get_memory(self, memory_id: str) -> MemoryRecord | None: ...

    def save_memory(self, memory: MemoryRecord) -> None: ...

    def delete_memory(self, memory_id: str) -> bool: ...

    def clear_memories(self) -> None: ...
