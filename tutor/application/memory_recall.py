"""How memories are matched to what was said: words, links and days."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta

from tutor.ports.memory import MemoryRecord

KEYWORD_MIN_RELATIVE_SCORE = 0.3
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


def tokens_of(text: str) -> list[str]:
    """Words plus, for accented ones, their tone-free form.

    Speech recognition often gets a Vietnamese tone wrong; the tone-free form
    still matches, while an exact match scores twice.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = []
    for token in TOKEN_RE.findall(normalized):
        if len(token) > 1 and token not in STOPWORDS:
            tokens.extend((token, f"~{fold(token)}"))
    return tokens


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def linked_ranking(
    seeds: Sequence[MemoryRecord], memories: Sequence[MemoryRecord]
) -> list[MemoryRecord]:
    """Memories that share a person, thing or place with the best keyword hits."""
    names = {
        memory.id: {fold(entity) for entity in memory.entities} for memory in memories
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


def days_mentioned(query: str, today: date) -> set[date]:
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


def keyword_ranking(
    query: str,
    memories: Sequence[MemoryRecord],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[MemoryRecord]:
    """BM25 over memory text; keeps hits close to the best keyword match."""
    query_terms = set(tokens_of(query))
    if not query_terms:
        return []
    documents = [
        tokens_of(" ".join((memory.text, *memory.entities))) for memory in memories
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
