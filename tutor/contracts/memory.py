from typing import Literal

from pydantic import BaseModel, Field

MemoryKind = Literal["preference", "fact", "profile"]


class MemoryItemResponse(BaseModel):
    id: str
    kind: MemoryKind
    text: str
    importance: float
    source: str
    created_at: str
    updated_at: str
    last_used_at: str | None
    expires_at: str | None


class MemoryListResponse(BaseModel):
    items: list[MemoryItemResponse]


class MemoryCreateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1_000)
    kind: MemoryKind = "fact"
    importance: float = Field(default=0.7, ge=0, le=1)
    expires_at: str | None = None


class MemoryUpdateRequest(BaseModel):
    text: str | None = Field(default=None, min_length=1, max_length=1_000)
    kind: MemoryKind | None = None
    importance: float | None = Field(default=None, ge=0, le=1)
    expires_at: str | None = None
