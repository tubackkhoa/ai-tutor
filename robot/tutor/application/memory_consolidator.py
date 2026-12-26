"""Hindsight-style retain and reflect for DORA's long-term memory.

- retain: after a completed turn, ask the chat model which durable memories the
  exchange contains, then store them through MemoryManager so the sensitive-data
  filter, deduplication, expiry, and item limit all still apply.
- reflect: once enough memories changed, consolidate them into one short
  profile summary that recall always includes.

Both run in the background, off the turn's latency path, one model call at a
time, and never raise into the turn: on any failure DORA keeps the
deterministic rule-based memory it already has.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any

from tutor.application.memory_manager import MemoryManager
from tutor.domain.memory_prompts import (
    MAX_RETAINED_PER_TURN,
    MAX_SUMMARY_CHARS,
    build_reflect_messages,
    build_retain_messages,
)
from tutor.domain.sharing import says_secret, share_level
from tutor.ports.llm import StreamingChatModel
from tutor.ports.memory import RETAINABLE_KINDS, MemoryCandidate, MemoryRecord

logger = logging.getLogger(__name__)

MIN_RETAIN_CHARS = 12
MAX_CANDIDATE_CHARS = 240
# Extraction proposes, the policy caps: only explicit rule-based facts (such as
# "my name is") reach the always-included pinned importance.
IMPORTANCE_CAPS = {
    "profile": 0.85,
    "preference": 0.8,
    "fact": 0.8,
    "object": 0.85,
    "event": 0.85,
    "episode": 0.6,
}
DEFAULT_IMPORTANCE = {
    "profile": 0.8,
    "preference": 0.7,
    "fact": 0.7,
    "object": 0.75,
    "event": 0.75,
    "episode": 0.45,
}


class MemoryConsolidator:
    def __init__(
        self,
        memory: MemoryManager,
        model: StreamingChatModel | None,
        *,
        reflect_every: int = 6,
        episode_ttl_days: int = 30,
        max_pending: int = 3,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._memory = memory
        self._model = model
        self._reflect_every = max(1, reflect_every)
        self._episode_ttl = timedelta(days=max(1, episode_ttl_days))
        self._max_pending = max_pending
        self._timeout_seconds = timeout_seconds
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def enabled(self) -> bool:
        return self._model is not None

    def schedule_retain(self, user_text: str, assistant_text: str | None) -> None:
        """Fire-and-forget retain; drops work instead of queueing without bound."""
        if not self.enabled or len(user_text.strip()) < MIN_RETAIN_CHARS:
            return
        if len(self._tasks) >= self._max_pending:
            logger.info("Memory retain skipped: %d tasks pending", len(self._tasks))
            return
        task = asyncio.create_task(self._retain_quietly(user_text, assistant_text))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def retain(
        self,
        user_text: str,
        assistant_text: str | None,
    ) -> list[MemoryRecord]:
        if not self.enabled or len(user_text.strip()) < MIN_RETAIN_CHARS:
            return []

        async with self._lock:
            known = await asyncio.to_thread(self._memory.related, user_text)
            zone = self._memory.timezone
            # Short labels: models copy "M2" reliably, long ids less so.
            labels = {f"M{n}": memory.id for n, memory in enumerate(known, 1)}
            raw = await self._complete(
                build_retain_messages(
                    user_text,
                    assistant_text,
                    [f"[M{n}] {memory.text}" for n, memory in enumerate(known, 1)],
                    now=datetime.now(zone),
                )
            )
            candidates = parse_candidates(raw, labels=labels, zone=zone)
            if says_secret(user_text):
                candidates = [replace(c, share="private") for c in candidates]
            stored = await asyncio.to_thread(self._store, candidates)
            for memory_id in parse_forgotten(raw, labels):
                await asyncio.to_thread(self._memory.delete, memory_id)

        if stored:
            changes = await asyncio.to_thread(self._memory.changes_since_summary)
            if changes >= self._reflect_every:
                await self.reflect()
        return stored

    async def reflect(self) -> MemoryRecord | None:
        if not self.enabled:
            return None
        async with self._lock:
            memories = await asyncio.to_thread(self._memory.memories_for_reflection)
            if not memories:
                return None
            raw = await self._complete(
                build_reflect_messages(
                    [
                        f"({memory.updated_at.date().isoformat()}) {memory.text}"
                        for memory in memories
                    ]
                )
            )
            summary = parse_summary(raw)
            if not summary:
                return None
            return await asyncio.to_thread(self._memory.set_summary, summary)

    async def drain(self) -> None:
        """Wait for scheduled work (tests and graceful shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def aclose(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await self.drain()

    async def _retain_quietly(
        self,
        user_text: str,
        assistant_text: str | None,
    ) -> None:
        try:
            stored = await self.retain(user_text, assistant_text)
            if stored:
                logger.info("Retained %d memories", len(stored))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - memory must never break a turn
            # Log the type only: provider messages may echo user content.
            logger.warning("Memory retain failed: %s", type(exc).__name__)

    async def _complete(self, messages: list[dict[str, str]]) -> str:
        assert self._model is not None

        async def collect() -> str:
            return "".join([delta async for delta in self._model.stream(messages)])

        return await asyncio.wait_for(collect(), timeout=self._timeout_seconds)

    def _store(self, candidates: Sequence[MemoryCandidate]) -> list[MemoryRecord]:
        stored: list[MemoryRecord] = []
        now = datetime.now(timezone.utc)
        for candidate in candidates:
            memory = self._memory.remember(
                candidate.text,
                kind=candidate.kind,
                importance=candidate.importance,
                source="retain",
                expires_at=(
                    now + self._episode_ttl if candidate.kind == "episode" else None
                ),
                entities=candidate.entities,
                event_at=candidate.event_at,
                replaces=candidate.replaces,
                share=candidate.share,
            )
            if memory:
                stored.append(memory)
        return stored


def parse_candidates(
    raw: str,
    *,
    labels: Mapping[str, str] | None = None,
    zone: tzinfo = timezone.utc,
) -> list[MemoryCandidate]:
    """Validated memories; ``labels`` maps the prompt's M1, M2... to stored ids."""
    payload = _json_object(raw)
    items = payload.get("memories") if payload else None
    if not isinstance(items, list):
        return []

    candidates: list[MemoryCandidate] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        text = item.get("text")
        if kind not in RETAINABLE_KINDS or not isinstance(text, str):
            continue
        text = " ".join(text.split())
        if not 3 <= len(text) <= MAX_CANDIDATE_CHARS:
            continue
        candidates.append(
            MemoryCandidate(
                kind=kind,
                text=text,
                importance=_importance(kind, item.get("importance")),
                entities=_entities(item.get("entities")),
                event_at=_event_time(item.get("event_at"), zone),
                replaces=_known_ids(item.get("replaces"), labels),
                share=share_level(text, item.get("share")),
            )
        )
        if len(candidates) >= MAX_RETAINED_PER_TURN:
            break
    return candidates


def parse_forgotten(raw: str, labels: Mapping[str, str]) -> tuple[str, ...]:
    """Ids the user asked to forget; only memories shown to the model count."""
    payload = _json_object(raw)
    return _known_ids(payload.get("forget") if payload else None, labels)


def _known_ids(value: Any, labels: Mapping[str, str] | None) -> tuple[str, ...]:
    if not isinstance(value, list) or not labels:
        return ()
    return tuple(
        labels[label] for label in value if isinstance(label, str) and label in labels
    )


def _entities(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    cleaned = (" ".join(item.split()) for item in value if isinstance(item, str))
    return tuple(dict.fromkeys(item for item in cleaned if 1 < len(item) <= 40))


def _event_time(value: Any, zone: tzinfo) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=zone)


def parse_summary(raw: str) -> str | None:
    payload = _json_object(raw)
    summary = payload.get("summary") if payload else None
    if not isinstance(summary, str):
        return None
    summary = " ".join(summary.split())
    return summary[:MAX_SUMMARY_CHARS] or None


def _importance(kind: str, value: Any) -> float:
    try:
        importance = float(value)
    except (TypeError, ValueError):
        importance = DEFAULT_IMPORTANCE[kind]
    return min(max(importance, 0.1), IMPORTANCE_CAPS[kind])


def _json_object(raw: str) -> dict[str, Any] | None:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None
