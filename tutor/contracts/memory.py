from typing import Literal

from pydantic import BaseModel, Field

MemoryKind = Literal[
    "preference", "fact", "profile", "object", "event", "episode", "summary"
]

Share = Literal["open", "ask", "private"]


class MemoryItemResponse(BaseModel):
    id: str
    name: str | None
    kind: MemoryKind
    text: str
    importance: float
    source: str
    created_at: str
    updated_at: str
    last_used_at: str | None
    expires_at: str | None
    entities: list[str] = Field(default_factory=list)
    event_at: str | None = None
    # Who may hear it from DORA; never classified reads as private.
    share: Share = "private"


class MemoryListResponse(BaseModel):
    items: list[MemoryItemResponse]


class MemoryCreateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    text: str = Field(min_length=1, max_length=1_000)
    kind: MemoryKind = "fact"
    importance: float = Field(default=0.7, ge=0, le=1)
    expires_at: str | None = None
    share: Share | None = None


class MemoryUpdateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    text: str | None = Field(default=None, min_length=1, max_length=1_000)
    kind: MemoryKind | None = None
    importance: float | None = Field(default=None, ge=0, le=1)
    expires_at: str | None = None
    share: Share | None = None


class MemoryCompactResponse(BaseModel):
    deleted_expired: int
    deleted_duplicates: int
    deleted_over_limit: int
    remaining: int


class MemoryReflectResponse(BaseModel):
    summary: MemoryItemResponse | None
    source_count: int
