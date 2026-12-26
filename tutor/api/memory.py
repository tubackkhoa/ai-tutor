from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from tutor.api.grown_up import grown_up_only
from tutor.api.session import services
from tutor.contracts.memory import (
    MemoryCompactResponse,
    MemoryCreateRequest,
    MemoryItemResponse,
    MemoryListResponse,
    MemoryReflectResponse,
    MemoryUpdateRequest,
)
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.memory import MemoryRecord

router = APIRouter(prefix="/api", dependencies=[Depends(grown_up_only)])


@router.get("/memories", response_model=MemoryListResponse)
async def list_memories(
    request: Request,
    name: str | None = Query(default=None, max_length=80),
) -> MemoryListResponse:
    memories = await asyncio.to_thread(
        services(request).memory_manager.list,
        name=name,
    )
    return MemoryListResponse(items=[_response(memory) for memory in memories])


@router.post("/memories", response_model=MemoryItemResponse, status_code=201)
async def create_memory(
    payload: MemoryCreateRequest,
    request: Request,
) -> MemoryItemResponse:
    expires_at = _parse_datetime(payload.expires_at)
    memory = await asyncio.to_thread(
        services(request).memory_manager.remember,
        payload.text,
        kind=payload.kind,
        importance=payload.importance,
        source="manual",
        expires_at=expires_at,
        name=payload.name,
        share=payload.share,
    )
    if not memory:
        raise HTTPException(
            status_code=422,
            detail="Memory is empty or appears to contain sensitive data.",
        )
    return _response(memory)


@router.patch("/memories/{memory_id}", response_model=MemoryItemResponse)
async def update_memory(
    memory_id: str,
    payload: MemoryUpdateRequest,
    request: Request,
) -> MemoryItemResponse:
    try:
        memory = await asyncio.to_thread(
            services(request).memory_manager.update,
            memory_id,
            text=payload.text,
            kind=payload.kind,
            importance=payload.importance,
            expires_at=_parse_datetime(payload.expires_at),
            name=payload.name,
            share=payload.share,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return _response(memory)


@router.post("/memories/compact", response_model=MemoryCompactResponse)
async def compact_memories(request: Request) -> MemoryCompactResponse:
    result = await asyncio.to_thread(services(request).memory_manager.compact)
    return MemoryCompactResponse(
        deleted_expired=result.deleted_expired,
        deleted_duplicates=result.deleted_duplicates,
        deleted_over_limit=result.deleted_over_limit,
        remaining=result.remaining,
    )


@router.post("/memories/reflect", response_model=MemoryReflectResponse)
async def reflect_memories(request: Request) -> MemoryReflectResponse:
    """Consolidate memories into the profile summary now (Hindsight reflect)."""
    consolidator = services(request).memory_consolidator
    if not consolidator.enabled:
        raise HTTPException(
            status_code=409,
            detail="Model-based memory is off (MEMORY_REASONING=rules or no API key).",
        )
    try:
        summary = await consolidator.reflect()
    except (ProviderUnavailableError, asyncio.TimeoutError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not reach the AI model to reflect on memories.",
        ) from exc
    memories = await asyncio.to_thread(
        services(request).memory_manager.memories_for_reflection
    )
    return MemoryReflectResponse(
        summary=_response(summary) if summary else None,
        source_count=len(memories),
    )


@router.delete("/memories/by-name/{memory_name}", status_code=204)
async def delete_memories_by_name(memory_name: str, request: Request) -> None:
    deleted = await asyncio.to_thread(
        services(request).memory_manager.delete_by_name,
        memory_name,
    )
    if deleted == 0:
        raise HTTPException(status_code=404, detail="No memories found for name.")


@router.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(memory_id: str, request: Request) -> None:
    deleted = await asyncio.to_thread(
        services(request).memory_manager.delete,
        memory_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found.")


@router.delete("/memories", status_code=204)
async def clear_memories(request: Request) -> None:
    await asyncio.to_thread(services(request).memory_manager.clear)


def _response(memory: MemoryRecord) -> MemoryItemResponse:
    return MemoryItemResponse(
        id=memory.id,
        name=memory.name,
        kind=memory.kind,
        text=memory.text,
        importance=memory.importance,
        source=memory.source,
        created_at=memory.created_at.isoformat(),
        updated_at=memory.updated_at.isoformat(),
        last_used_at=(memory.last_used_at.isoformat() if memory.last_used_at else None),
        expires_at=memory.expires_at.isoformat() if memory.expires_at else None,
        entities=list(memory.entities),
        event_at=memory.event_at.isoformat() if memory.event_at else None,
        share=memory.share or "private",
    )


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="expires_at must be an ISO-8601 timestamp.",
        ) from exc
