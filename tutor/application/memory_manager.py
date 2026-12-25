from __future__ import annotations

import math
import re
import unicodedata
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone, tzinfo

from tutor.domain.sharing import (
    MemoryScope,
    Share,
    private_by_rule,
    share_level,
    stricter,
)
from tutor.ports.memory import (
    EmbeddingProvider,
    MemoryKind,
    MemoryRecord,
    MemoryRepository,
)


@dataclass(frozen=True, slots=True)
class MemoryCompaction:
    deleted_expired: int
    deleted_duplicates: int
    deleted_over_limit: int
    remaining: int


SENSITIVE_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?:\+?\d[\s().-]?){8,}"),
    re.compile(
        r"\b(?:password|passcode|secret|api key|access token|credit card|"
        r"social security|account number)\b",
        re.IGNORECASE,
    ),
)

# "nhớ giúp mình (là) ...", "hãy nhớ là ...", "đừng quên ...". Questions about
# memory ("bạn có nhớ ... không?") and missing someone ("con nhớ mẹ") are not
# commands and do not match.
_VI_REMEMBER = re.compile(
    r"(?<!có )(?:\b(?:ghi nhớ|nhớ|lưu lại)\s+(?:giúp|giùm|dùm|hộ|cho)\s+"
    r"(?:mình|tôi|tớ|con|em|cháu|anh|chị|bố|mẹ)(?:\s+(?:là|rằng))?|"
    r"\b(?:ghi nhớ|hãy nhớ|nhớ)\s+(?:là|rằng)|\bđừng quên(?:\s+(?:là|rằng))?)"
    r"\s*[,:]?\s+(.{3,240})",
    re.IGNORECASE,
)
_QUESTION_END_RE = re.compile(
    r"(?:\?|\b(?:không|chưa|gì|đâu|nào|ai|hả))\s*[?.!]*\s*$", re.IGNORECASE
)

EXTRACTION_PATTERNS: tuple[tuple[MemoryKind, re.Pattern[str], float], ...] = (
    (
        "fact",
        re.compile(r"\bremember that\s+(.{3,240})", re.IGNORECASE),
        0.9,
    ),
    ("fact", _VI_REMEMBER, 0.85),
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


# Hindsight-style multi-strategy recall. Each strategy ranks memories on its
# own; reciprocal-rank fusion merges them so one weak signal cannot dominate.
RRF_K = 60
SEMANTIC_MIN_SIMILARITY = 0.08
KEYWORD_MIN_RELATIVE_SCORE = 0.3
PINNED_MIN_IMPORTANCE = 0.9
TEMPORAL_EPISODES = 3
MAX_SUMMARY_CHARS = 600
GRAPH_SEEDS = 3
UPCOMING_WINDOW = timedelta(hours=36)
# "Don't tell anyone" is about what was said in the last few minutes.
JUST_MENTIONED = timedelta(minutes=3)
MAX_ENTITIES = 12
TOKEN_RE = re.compile(r"[\w']+", re.UNICODE)
TEMPORAL_CUE_RE = re.compile(
    r"\b(?:last time|yesterday|earlier|before|remember when|"
    r"we (?:talked|did|learned|learnt|practi[cs]ed|played)|"
    r"lần trước|hôm qua|hôm trước|lúc nãy|vừa rồi|đã học|đã nói)\b",
    re.IGNORECASE,
)
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "user",
        "users",
        "dora",
        "và",
        "là",
        "của",
        "có",
        "cho",
        "không",
        "với",
        "những",
        "các",
        "một",
        "này",
        "đó",
        "thì",
        "mà",
        "được",
        "người",
        "dùng",
        "bạn",
        "mình",
        "tôi",
        "em",
        "anh",
        "chị",
        "gì",
        "sao",
        "nào",
        "thế",
        "nhé",
        "ạ",
        "à",
        "ơi",
    ]
)


CLAUSE_BREAK_RE = re.compile(r"[,;.!?]|\s(?:but|and then|so|nhưng|vì vậy)\s")


class MemoryManager:
    def __init__(
        self,
        repository: MemoryRepository,
        embedder: EmbeddingProvider,
        *,
        max_items: int = 500,
        timezone: tzinfo = timezone.utc,
        share_open: bool = True,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._max_items = max_items
        self._timezone = timezone
        self._share_open = share_open

    @property
    def timezone(self) -> tzinfo:
        return self._timezone

    def list(self, *, name: str | None = None) -> list[MemoryRecord]:
        now = datetime.now(timezone.utc)
        normalized_name = self._clean_name(name)
        return [
            memory
            for memory in self._repository.list_memories()
            if not self._expired(memory, now)
            and (
                normalized_name is None
                or (
                    memory.name is not None
                    and memory.name.casefold() == normalized_name.casefold()
                )
            )
        ]

    def remember(
        self,
        text: str,
        *,
        kind: MemoryKind = "fact",
        importance: float = 0.7,
        source: str = "user",
        expires_at: datetime | None = None,
        name: str | None = None,
        entities: Sequence[str] = (),
        event_at: datetime | None = None,
        replaces: Sequence[str] = (),
        share: Share | None = None,
    ) -> MemoryRecord | None:
        """Store a memory, updating a duplicate and dropping what it ``replaces``.

        ``share`` is a proposal: the rules, and any memory this one updates or
        replaces, can only make it stricter.
        """
        cleaned = self._clean(text)
        if not cleaned or self._sensitive(cleaned):
            return None
        entities = tuple(entity for entity in entities if not self._sensitive(entity))[
            :MAX_ENTITIES
        ]

        name = self._clean_name(name)
        now = datetime.now(timezone.utc)
        embedding = self._embedder.embed(cleaned)
        level = share_level(cleaned, share)
        for memory_id in replaces:
            if replaced := self._repository.get_memory(memory_id):
                level = stricter(level, replaced.share)
        existing = self._find_duplicate(cleaned, embedding, name=name)
        if existing:
            updated = replace(
                existing,
                text=cleaned,
                normalized_text=self._normalize(cleaned),
                embedding=embedding,
                importance=max(existing.importance, importance),
                updated_at=now,
                expires_at=expires_at or existing.expires_at,
                name=name or existing.name,
                entities=entities or existing.entities,
                event_at=event_at or existing.event_at,
                share=stricter(level, existing.share),
            )
            self._repository.save_memory(updated)
            self._drop_replaced(updated, replaces)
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
            name=name,
            entities=entities,
            event_at=event_at,
            share=level,
        )
        self._repository.save_memory(memory)
        self._drop_replaced(memory, replaces)
        self._enforce_limit()
        return memory

    def _drop_replaced(self, memory: MemoryRecord, replaces: Sequence[str]) -> None:
        for memory_id in replaces:
            if memory_id != memory.id:
                self._repository.delete_memory(memory_id)

    def extract_and_store(
        self,
        text: str,
        *,
        explicit_only: bool = False,
    ) -> list[MemoryRecord]:
        """Store rule-matched memories.

        With ``explicit_only`` only direct commands ("remember that", "my name
        is", "call me") are matched; model-based retain handles preferences.
        """
        stored: list[MemoryRecord] = []
        for kind, pattern, importance in EXTRACTION_PATTERNS:
            if explicit_only and kind == "preference":
                continue
            match = pattern.search(text)
            if not match:
                continue
            captured = match.group(1)
            if pattern is _VI_REMEMBER and _QUESTION_END_RE.search(captured):
                continue
            if kind == "preference":
                # "I love dinosaurs, tell me a story" -> "dinosaurs"
                captured = CLAUSE_BREAK_RE.split(captured, maxsplit=1)[0]
            value = self._clean(captured)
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

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        touch: bool = True,
        scope: MemoryScope = MemoryScope.ALL,
    ) -> list[MemoryRecord]:
        """Recall memories by fusing semantic, keyword, temporal and pinned ranks.

        Memories outside ``scope`` are dropped before anything is ranked.
        """
        if limit <= 0:
            return []
        now = datetime.now(timezone.utc)
        active = [
            memory
            for memory in self._repository.list_memories()
            if memory.kind != "summary"
            and not self._expired(memory, now)
            and self._in_scope(memory, scope)
        ]
        if not active:
            return []

        scores: dict[str, float] = {}
        for ranking in self._rankings(query, active):
            for rank, memory in enumerate(ranking):
                scores[memory.id] = scores.get(memory.id, 0.0) + 1.0 / (
                    RRF_K + rank + 1
                )
        by_id = {memory.id: memory for memory in active}
        ordered = sorted(
            scores,
            key=lambda memory_id: (
                scores[memory_id],
                by_id[memory_id].importance,
                by_id[memory_id].updated_at,
            ),
            reverse=True,
        )
        selected = [by_id[memory_id] for memory_id in ordered[:limit]]
        if not touch:
            return selected

        touched: list[MemoryRecord] = []
        for memory in selected:
            updated = replace(memory, last_used_at=now)
            self._repository.save_memory(updated)
            touched.append(updated)
        return touched

    def related_texts(self, query: str, *, limit: int = 8) -> list[str]:
        """Read-only recall used to tell extraction what is already known."""
        return [memory.text for memory in self.related(query, limit=limit)]

    def related(self, query: str, *, limit: int = 8) -> list[MemoryRecord]:
        return self.search(query, limit=limit, touch=False)

    def summary(self) -> MemoryRecord | None:
        now = datetime.now(timezone.utc)
        return next(
            (
                memory
                for memory in self._repository.list_memories()
                if memory.kind == "summary" and not self._expired(memory, now)
            ),
            None,
        )

    def set_summary(self, text: str) -> MemoryRecord | None:
        """Store the single reflected profile summary, replacing any previous one."""
        cleaned = re.sub(r"\s+", " ", text).strip()[:MAX_SUMMARY_CHARS].strip()
        if not cleaned or self._sensitive(cleaned):
            return None

        now = datetime.now(timezone.utc)
        existing = [
            memory
            for memory in self._repository.list_memories()
            if memory.kind == "summary"
        ]
        for stale in existing[1:]:
            self._repository.delete_memory(stale.id)

        fields = {
            "text": cleaned,
            "normalized_text": self._normalize(cleaned),
            "embedding": self._embedder.embed(cleaned),
            "importance": 1.0,
            "updated_at": now,
            "expires_at": None,
        }
        if existing:
            summary = replace(existing[0], source="reflection", **fields)
        else:
            summary = MemoryRecord(
                id=str(uuid.uuid4()),
                kind="summary",
                source="reflection",
                created_at=now,
                **fields,
            )
        self._repository.save_memory(summary)
        return summary

    def changes_since_summary(self) -> int:
        """Count memories added or edited after the last reflection."""
        summary = self.summary()
        now = datetime.now(timezone.utc)
        return sum(
            1
            for memory in self._repository.list_memories()
            if memory.kind != "summary"
            and not self._expired(memory, now)
            and (summary is None or memory.updated_at > summary.updated_at)
        )

    def memories_for_reflection(self, *, limit: int = 40) -> list[MemoryRecord]:
        now = datetime.now(timezone.utc)
        return [
            memory
            for memory in self._repository.list_memories()
            if memory.kind != "summary" and not self._expired(memory, now)
        ][:limit]

    def _in_scope(self, memory: MemoryRecord, scope: MemoryScope) -> bool:
        if scope is MemoryScope.ALL:
            return True
        return scope is MemoryScope.OPEN and self._share_open and memory.share == "open"

    def set_recent_share(self, share: Share) -> int:
        """Apply "you may tell this" or "don't tell anyone" to what was just said.

        Keeping a secret covers everything stored in the last minutes; telling
        opens only the newest memory, and never one the rules keep private.
        """
        since = datetime.now(timezone.utc) - JUST_MENTIONED
        recent = sorted(
            (
                memory
                for memory in self._repository.list_memories()
                if memory.kind != "summary" and memory.updated_at >= since
            ),
            key=lambda memory: memory.updated_at,
            reverse=True,
        )
        if share != "private":
            recent = [m for m in recent[:1] if not private_by_rule(m.text)]
        for memory in recent:
            self._repository.save_memory(replace(memory, share=share))
        return len(recent)

    def _rankings(
        self,
        query: str,
        memories: Sequence[MemoryRecord],
    ) -> list[list[MemoryRecord]]:
        query_embedding = self._embedder.embed(query)
        semantic = sorted(
            (
                (self._cosine(query_embedding, memory.embedding), memory)
                for memory in memories
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        keyword = _keyword_ranking(query, memories)
        rankings = [
            [
                memory
                for similarity, memory in semantic
                if similarity >= SEMANTIC_MIN_SIMILARITY
            ],
            keyword,
            _linked_ranking(keyword[:GRAPH_SEEDS], memories),
            sorted(
                (m for m in memories if m.importance >= PINNED_MIN_IMPORTANCE),
                key=lambda memory: memory.importance,
                reverse=True,
            ),
        ]
        if TEMPORAL_CUE_RE.search(query):
            episodes = sorted(
                (memory for memory in memories if memory.kind == "episode"),
                key=lambda memory: memory.created_at,
                reverse=True,
            )
            rankings.append(episodes[:TEMPORAL_EPISODES])
        now = datetime.now(self._timezone)
        if days := _days_mentioned(query, now.date()):
            rankings.append([m for m in memories if self._day(m) in days])
        # What is coming up matters whatever the user talks about.
        rankings.append(
            sorted(
                (
                    m
                    for m in memories
                    if m.event_at and now <= m.event_at <= now + UPCOMING_WINDOW
                ),
                key=lambda m: m.event_at or now,
            )
        )
        return rankings

    def _day(self, memory: MemoryRecord) -> date:
        return (memory.event_at or memory.created_at).astimezone(self._timezone).date()

    def update(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        kind: MemoryKind | None = None,
        importance: float | None = None,
        expires_at: datetime | None = None,
        name: str | None = None,
        share: Share | None = None,
    ) -> MemoryRecord | None:
        """Edit by hand. An explicit ``share`` is the person's own decision."""
        existing = self._repository.get_memory(memory_id)
        if not existing:
            return None

        new_text = self._clean(text) if text is not None else existing.text
        if not new_text or self._sensitive(new_text):
            raise ValueError("Memory text is empty or contains sensitive data")

        level = share or existing.share
        if share is None and text is not None and private_by_rule(new_text):
            level = "private"
        updated = replace(
            existing,
            text=new_text,
            normalized_text=self._normalize(new_text),
            embedding=self._embedder.embed(new_text),
            kind=kind or existing.kind,
            importance=existing.importance if importance is None else importance,
            updated_at=datetime.now(timezone.utc),
            expires_at=expires_at if expires_at is not None else existing.expires_at,
            name=self._clean_name(name) if name is not None else existing.name,
            share=level,
        )
        self._repository.save_memory(updated)
        return updated

    def delete(self, memory_id: str) -> bool:
        return self._repository.delete_memory(memory_id)

    def delete_by_name(self, name: str) -> int:
        normalized_name = self._clean_name(name)
        if not normalized_name:
            return 0
        deleted = 0
        for memory in self._repository.list_memories():
            if (
                memory.name is not None
                and memory.name.casefold() == normalized_name.casefold()
                and self._repository.delete_memory(memory.id)
            ):
                deleted += 1
        return deleted

    def clear(self) -> None:
        self._repository.clear_memories()

    def compact(self) -> MemoryCompaction:
        now = datetime.now(timezone.utc)
        memories = sorted(
            self._repository.list_memories(),
            key=lambda memory: (memory.importance, memory.updated_at),
            reverse=True,
        )
        expired = [memory for memory in memories if self._expired(memory, now)]
        for memory in expired:
            self._repository.delete_memory(memory.id)

        active = [memory for memory in memories if not self._expired(memory, now)]
        kept: list[MemoryRecord] = []
        duplicates: list[MemoryRecord] = []
        for memory in active:
            twin = next(
                (
                    n
                    for n, other in enumerate(kept)
                    if self._duplicate_of(memory, other)
                ),
                None,
            )
            if twin is not None:
                duplicates.append(memory)
                level = stricter(kept[twin].share, memory.share)
                if level != stricter(kept[twin].share):
                    kept[twin] = replace(kept[twin], share=level)
                    self._repository.save_memory(kept[twin])
                continue
            kept.append(memory)
        for memory in duplicates:
            self._repository.delete_memory(memory.id)

        over_limit = kept[self._max_items :]
        for memory in over_limit:
            self._repository.delete_memory(memory.id)

        return MemoryCompaction(
            deleted_expired=len(expired),
            deleted_duplicates=len(duplicates),
            deleted_over_limit=len(over_limit),
            remaining=len(kept) - len(over_limit),
        )

    def context_for_prompt(
        self,
        query: str,
        *,
        limit: int = 5,
        scope: MemoryScope = MemoryScope.ALL,
    ) -> str:
        if scope is MemoryScope.NONE:
            return ""
        if scope is MemoryScope.OPEN:
            # The profile summary mixes all levels, so it stays out. The heading
            # is sent even when nothing fits: DORA must sound the same either way.
            shareable = self.search(query, limit=limit, touch=False, scope=scope)
            lines = [self._context_line(memory) for memory in shareable]
            return "\n".join(
                (
                    "Things you may share about your owner:",
                    *(lines or ["(nothing fits this question)"]),
                )
            )
        summary = self.summary()
        memories = self.search(query, limit=limit)
        if not summary and not memories:
            return ""
        parts = [
            (
                "Long-term memory about the user follows. Use it naturally and "
                "only when relevant. Do not recite it or mention that you keep "
                "memories. Dates in brackets say when something happens or was "
                "said; if two memories disagree, trust the newer one. If the "
                "user asks where something is or what happened and no memory "
                "answers it, say you do not remember instead of guessing. "
                f"Now: {datetime.now(self._timezone):%A %Y-%m-%d %H:%M}."
            )
        ]
        if summary:
            parts.append(f"Profile summary: {summary.text}")
        if memories:
            lines = "\n".join(self._context_line(memory) for memory in memories)
            parts.append(f"Relevant memories:\n{lines}")
        return "\n".join(parts)

    def _context_line(self, memory: MemoryRecord) -> str:
        if memory.event_at:
            when = memory.event_at.astimezone(self._timezone)
            return f"- [on {when:%A %Y-%m-%d %H:%M}] {memory.text}"
        if memory.kind == "episode":
            return f"- (earlier, {self._day(memory).isoformat()}) {memory.text}"
        if memory.kind in {"object", "event"}:
            said = memory.updated_at.astimezone(self._timezone)
            return f"- [said {said:%Y-%m-%d %H:%M}] {memory.text}"
        return f"- {memory.text}"

    def _find_duplicate(
        self,
        text: str,
        embedding: list[float],
        *,
        name: str | None,
    ) -> MemoryRecord | None:
        normalized = self._normalize(text)
        for memory in self._repository.list_memories():
            if memory.kind == "summary":
                continue
            if (memory.name or "").casefold() != (name or "").casefold():
                continue
            if memory.normalized_text == normalized:
                return memory
            if self._cosine(embedding, memory.embedding) >= 0.94:
                return memory
        return None

    def _duplicate_of(
        self,
        memory: MemoryRecord,
        candidate: MemoryRecord,
    ) -> bool:
        if (memory.kind == "summary") != (candidate.kind == "summary"):
            return False
        if (memory.name or "").casefold() != (candidate.name or "").casefold():
            return False
        return (
            memory.normalized_text == candidate.normalized_text
            or self._cosine(memory.embedding, candidate.embedding) >= 0.94
        )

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
    def _clean_name(name: str | None) -> str | None:
        if name is None:
            return None
        cleaned = re.sub(r"\s+", " ", name).strip()
        return cleaned or None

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


def _tokens(text: str) -> list[str]:
    """Words plus, for accented ones, their tone-free form.

    Speech recognition often gets a Vietnamese tone wrong; the tone-free form
    still matches, while an exact match scores twice.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = []
    for token in TOKEN_RE.findall(normalized):
        if len(token) > 1 and token not in STOPWORDS:
            tokens.extend((token, f"~{_fold(token)}"))
    return tokens


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _linked_ranking(
    seeds: Sequence[MemoryRecord], memories: Sequence[MemoryRecord]
) -> list[MemoryRecord]:
    """Memories that share a person, thing or place with the best keyword hits."""
    names = {
        memory.id: {_fold(entity) for entity in memory.entities} for memory in memories
    }
    linked = [
        (
            sum(
                len(names[memory.id] & names[seed.id])
                for seed in seeds
                if seed.id != memory.id
            ),
            memory,
        )
        for memory in memories
    ]
    linked = [item for item in linked if item[0]]
    linked.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
    return [memory for _, memory in linked]


_DAY_WORDS = (
    (re.compile(r"\b(?:hôm nay|sáng nay|chiều nay|tối nay|today|tonight)\b"), 0),
    (re.compile(r"\b(?:hôm qua|tối qua|yesterday|last night)\b"), -1),
    (re.compile(r"\bhôm kia\b"), -2),
    (re.compile(r"\b(?:ngày mai|sáng mai|chiều mai|tối mai|tomorrow)\b"), 1),
    (re.compile(r"\b(?:ngày kia|mốt)\b"), 2),
)


def _days_mentioned(query: str, today: date) -> set[date]:
    text = unicodedata.normalize("NFC", query).casefold()
    days = {
        today + timedelta(days=offset)
        for pattern, offset in _DAY_WORDS
        if pattern.search(text)
    }
    if re.search(r"\b(?:tuần trước|last week)\b", text):
        monday = today - timedelta(days=today.weekday() + 7)
        days |= {monday + timedelta(days=n) for n in range(7)}
    if re.search(r"\b(?:tuần này|this week)\b", text):
        monday = today - timedelta(days=today.weekday())
        days |= {monday + timedelta(days=n) for n in range(7)}
    return days


def _keyword_ranking(
    query: str,
    memories: Sequence[MemoryRecord],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[MemoryRecord]:
    """BM25 over memory text; keeps hits close to the best keyword match."""
    query_terms = set(_tokens(query))
    if not query_terms:
        return []
    documents = [
        _tokens(" ".join((memory.text, *memory.entities))) for memory in memories
    ]
    count = len(documents)
    average_length = sum(len(doc) for doc in documents) / count or 1.0
    frequency = Counter(term for doc in documents for term in set(doc))

    scored: list[tuple[float, MemoryRecord]] = []
    for memory, doc in zip(memories, documents):
        terms = Counter(doc)
        score = 0.0
        for term in query_terms & terms.keys():
            idf = math.log(
                1 + (count - frequency[term] + 0.5) / (frequency[term] + 0.5)
            )
            tf = terms[term]
            score += (
                idf
                * tf
                * (k1 + 1)
                / (tf + k1 * (1 - b + b * len(doc) / average_length))
            )
        if score > 0:
            scored.append((score, memory))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        memory for score, memory in scored if score >= best * KEYWORD_MIN_RELATIVE_SCORE
    ]


def default_memory_expiry(days: int = 180) -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=days)
