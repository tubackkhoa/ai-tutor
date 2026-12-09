from __future__ import annotations

import math
import re
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from tutor.ports.memory import (
    EmbeddingProvider,
    MemoryKind,
    MemoryRecord,
    MemoryRepository,
)

SENSITIVE_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?:\+?\d[\s().-]?){8,}"),
    re.compile(
        r"\b(?:password|passcode|secret|api key|access token|credit card|"
        r"social security|account number)\b",
        re.IGNORECASE,
    ),
)

EXTRACTION_PATTERNS: tuple[tuple[MemoryKind, re.Pattern[str], float], ...] = (
    (
        "fact",
        re.compile(r"\bremember that\s+(.{3,240})", re.IGNORECASE),
        0.9,
    ),
    (
        "profile",
        re.compile(
            r"\b(?:my name is|call me)\s+([A-Za-zÀ-ỹ][\w À-ỹ'-]{1,40})",
            re.IGNORECASE,
        ),
        0.95,
    ),
    (
        "preference",
        re.compile(
            r"\b(?:i like|i love|i enjoy|i prefer)\s+(.{3,180})",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "preference",
        re.compile(r"\bmy favorite\s+(.{3,180})", re.IGNORECASE),
        0.8,
    ),
)


class MemoryManager:
    def __init__(
        self,
        repository: MemoryRepository,
        embedder: EmbeddingProvider,
        *,
        max_items: int = 500,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._max_items = max_items

    def list(self) -> list[MemoryRecord]:
        now = datetime.now(timezone.utc)
        return [
            memory
            for memory in self._repository.list_memories()
            if not self._expired(memory, now)
        ]

    def remember(
        self,
        text: str,
        *,
        kind: MemoryKind = "fact",
        importance: float = 0.7,
        source: str = "user",
        expires_at: datetime | None = None,
    ) -> MemoryRecord | None:
        cleaned = self._clean(text)
        if not cleaned or self._sensitive(cleaned):
            return None

        now = datetime.now(timezone.utc)
        embedding = self._embedder.embed(cleaned)
        existing = self._find_duplicate(cleaned, embedding)
        if existing:
            updated = replace(
                existing,
                text=cleaned,
                normalized_text=self._normalize(cleaned),
                embedding=embedding,
                importance=max(existing.importance, importance),
                updated_at=now,
                expires_at=expires_at or existing.expires_at,
            )
            self._repository.save_memory(updated)
            return updated

        memory = MemoryRecord(
            id=str(uuid.uuid4()),
            kind=kind,
            text=cleaned,
            normalized_text=self._normalize(cleaned),
            embedding=embedding,
            importance=importance,
            source=source,
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
        )
        self._repository.save_memory(memory)
        self._enforce_limit()
        return memory

    def extract_and_store(self, text: str) -> list[MemoryRecord]:
        stored: list[MemoryRecord] = []
        for kind, pattern, importance in EXTRACTION_PATTERNS:
            match = pattern.search(text)
            if not match:
                continue
            value = self._clean(match.group(1))
            if kind == "profile" and match.re.pattern.startswith(r"\b(?:my name"):
                value = f"Tên người dùng là {value}"
            elif kind == "preference" and match.re.pattern.startswith(r"\b(?:i like"):
                value = f"Người dùng thích {value}"
            memory = self.remember(
                value,
                kind=kind,
                importance=importance,
                source="conversation",
            )
            if memory:
                stored.append(memory)
                break
        return stored

    def search(self, query: str, *, limit: int = 5) -> list[MemoryRecord]:
        query_embedding = self._embedder.embed(query)
        now = datetime.now(timezone.utc)
        scored: list[tuple[float, MemoryRecord]] = []

        for memory in self._repository.list_memories():
            if self._expired(memory, now):
                continue
            similarity = self._cosine(query_embedding, memory.embedding)
            age_days = max(0.0, (now - memory.updated_at).total_seconds() / 86400)
            recency = 1.0 / (1.0 + age_days / 30)
            score = similarity * 0.72 + memory.importance * 0.2 + recency * 0.08
            if similarity >= 0.08 or memory.importance >= 0.9:
                scored.append((score, memory))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [memory for _, memory in scored[:limit]]
        touched: list[MemoryRecord] = []
        for memory in selected:
            updated = replace(memory, last_used_at=now)
            self._repository.save_memory(updated)
            touched.append(updated)
        return touched

    def update(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        kind: MemoryKind | None = None,
        importance: float | None = None,
        expires_at: datetime | None = None,
    ) -> MemoryRecord | None:
        existing = self._repository.get_memory(memory_id)
        if not existing:
            return None

        new_text = self._clean(text) if text is not None else existing.text
        if not new_text or self._sensitive(new_text):
            raise ValueError("Memory text is empty or contains sensitive data")

        updated = replace(
            existing,
            text=new_text,
            normalized_text=self._normalize(new_text),
            embedding=self._embedder.embed(new_text),
            kind=kind or existing.kind,
            importance=existing.importance if importance is None else importance,
            updated_at=datetime.now(timezone.utc),
            expires_at=expires_at if expires_at is not None else existing.expires_at,
        )
        self._repository.save_memory(updated)
        return updated

    def delete(self, memory_id: str) -> bool:
        return self._repository.delete_memory(memory_id)

    def clear(self) -> None:
        self._repository.clear_memories()

    def context_for_prompt(self, query: str, *, limit: int = 5) -> str:
        memories = self.search(query, limit=limit)
        if not memories:
            return ""
        lines = "\n".join(f"- {memory.text}" for memory in memories)
        return (
            "Relevant long-term user memories follow. Use them naturally only "
            "when relevant. Do not repeat them unnecessarily.\n"
            f"{lines}"
        )

    def _find_duplicate(
        self,
        text: str,
        embedding: list[float],
    ) -> MemoryRecord | None:
        normalized = self._normalize(text)
        for memory in self._repository.list_memories():
            if memory.normalized_text == normalized:
                return memory
            if self._cosine(embedding, memory.embedding) >= 0.94:
                return memory
        return None

    def _enforce_limit(self) -> None:
        memories = self._repository.list_memories()
        if len(memories) <= self._max_items:
            return
        for memory in memories[self._max_items :]:
            self._repository.delete_memory(memory.id)

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:!?\"'")

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().casefold()

    @staticmethod
    def _sensitive(text: str) -> bool:
        return any(pattern.search(text) for pattern in SENSITIVE_PATTERNS)

    @staticmethod
    def _expired(memory: MemoryRecord, now: datetime) -> bool:
        return bool(memory.expires_at and memory.expires_at <= now)

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        if not left or not right:
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if not left_norm or not right_norm:
            return 0.0
        return dot / (left_norm * right_norm)


def default_memory_expiry(days: int = 180) -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=days)
