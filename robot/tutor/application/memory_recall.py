"""How memories are matched to what was said: words, links and days."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from functools import lru_cache

from tutor.ports.memory import MemoryRecord

KEYWORD_MIN_RELATIVE_SCORE = 0.3
VARIANT_WEIGHT = 0.6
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

# Words that only ask or mark a tense; skipped in the question, not in memories.
QUESTION_WORDS = frozenset(
    [
        "đâu",
        "ở",
        "rồi",
        "nhỉ",
        "nhớ",
        "mấy",
        "ấy",
        "hay",
        "vậy",
        "hả",
        "nha",
        "đi",
        "bao",
        "giờ",
        "chưa",
        "đúng",
        "để",
        "đang",
        "đã",
        "sẽ",
        "phải",
    ]
)
# "cho", "ban", "co" and "la" stay: without accents they may be chó, bàn, cô, lá.
_FOLDED_FILLER = frozenset(
    [
        "minh",
        "cua",
        "gi",
        "nay",
        "do",
        "thi",
        "ma",
        "duoc",
        "nguoi",
        "dung",
        "toi",
        "em",
        "anh",
        "chi",
        "sao",
        "nao",
        "the",
        "nhe",
        "voi",
        "nhung",
        "cac",
        "mot",
        "khong",
        "dau",
        "roi",
        "nhi",
        "may",
        "ay",
        "vay",
        "ha",
        "nha",
        "di",
        "chua",
        "dang",
        "da",
        "se",
        "phai",
        "de",
        "o",
    ]
)


def same_words(left: str, right: str) -> bool:
    return sorted(TOKEN_RE.findall(_plain(left))) == sorted(
        TOKEN_RE.findall(_plain(right))
    )


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


@lru_cache(maxsize=2048)
def tokens_of(text: str) -> tuple[str, ...]:
    """Words, their tone-free forms, and pairs of neighbouring words.

    Speech recognition often gets a Vietnamese tone wrong; the tone-free form
    still matches, while an exact match scores twice. Most Vietnamese words are
    two syllables, so "xe đạp" as a pair says more than "xe" and "đạp" apart.
    """
    return tuple(_tokens(text, STOPWORDS))


def query_terms(query: str) -> dict[str, float]:
    """What to look for, with a weight; question words are left out."""
    skipped = STOPWORDS | QUESTION_WORDS
    if query.isascii():
        # Typed without accents, so the filler words have none either.
        skipped |= _FOLDED_FILLER
    terms = dict.fromkeys(_tokens(query, skipped), 1.0)
    for word in TOKEN_RE.findall(_plain(query)):
        for variant in _VARIANTS.get(word, ()):
            for term in _tokens(variant, skipped):
                terms.setdefault(term, VARIANT_WEIGHT)
    return terms


def _tokens(text: str, skipped: frozenset[str]) -> list[str]:
    tokens: list[str] = []
    previous = ""
    for token in TOKEN_RE.findall(_plain(text)):
        if (len(token) < 2 and not token.isdigit()) or token in skipped:
            previous = ""
            continue
        plain = fold(token)
        tokens.extend((token, f"~{plain}"))
        if previous:
            tokens.append(f"{previous}_{plain}")
        previous = plain
    return tokens


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# Regional words for the same thing. Only what a dictionary lists as variants,
# so that a match never rests on a guess.
_VARIANT_GROUPS = (
    ("bố", "ba", "cha"),
    ("mẹ", "má"),
    ("lợn", "heo"),
    ("quả", "trái"),
    ("mũ", "nón"),
    ("ô", "dù"),
    ("bát", "chén"),
    ("thìa", "muỗng"),
    ("chăn", "mền"),
    ("màn", "mùng"),
    ("tất", "vớ"),
    ("xem", "coi"),
    ("ngã", "té"),
    ("béo", "mập"),
    ("hoa", "bông"),
    ("sách", "truyện"),
    ("tivi", "ti vi"),
    ("ngô", "bắp"),
)
_VARIANTS = {
    word: tuple(other for other in group if other != word)
    for group in _VARIANT_GROUPS
    for word in group
}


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
    (re.compile(r"\b(?:hom nay|(?:sang|trua|chieu|toi) nay|today|tonight)\b"), 0),
    (re.compile(r"\b(?:hom qua|(?:dem|toi) qua|yesterday|last night)\b"), -1),
    (re.compile(r"\bhom kia\b"), -2),
    (re.compile(r"\b(?:(?:ngay|sang|trua|chieu|toi) mai|tomorrow)\b"), 1),
    (re.compile(r"^mai\b(?! (?:la|ten))"), 1),
    (re.compile(r"\bngay kia\b"), 2),
)
_WEEKDAYS = {
    "hai": 0,
    "ba": 1,
    "tu": 2,
    "nam": 3,
    "sau": 4,
    "bay": 5,
    "chu nhat": 6,
}
_WEEKDAY_RE = re.compile(
    r"\b(?:thu (hai|ba|tu|nam|sau|bay)|(chu nhat))\b"
    r"(?: (tuan truoc|vua roi|vua qua|truoc|tuan nay|nay|toi|tuan sau|tuan toi))?"
)
_NUMBERS = dict(
    zip(
        ["mot", "hai", "ba", "tu", "nam", "sau", "bay", "tam", "chin", "muoi"],
        range(1, 11),
        strict=True,
    )
)
_MONTH_RE = re.compile(
    r"\b(?:(dau|giua|cuoi) )?thang (\d{1,2}|muoi mot|muoi hai|gieng|chap|"
    + "|".join(_NUMBERS)
    + r"|nay|truoc|sau)\b"
)
_AGO_RE = re.compile(r"\b(\d{1,2}|" + "|".join(_NUMBERS) + r") (?:hom|ngay) truoc\b")


def days_mentioned(query: str, today: date) -> set[date]:
    """The days a question is about; accents are not needed."""
    text = fold(unicodedata.normalize("NFC", query))
    days = {
        today + timedelta(days=offset)
        for pattern, offset in _DAY_WORDS
        if pattern.search(text)
    }
    if re.search(r"\bmốt\b", unicodedata.normalize("NFC", query).casefold()):
        days.add(today + timedelta(days=2))
    for match in _AGO_RE.finditer(text):
        days.add(today - timedelta(days=_number(match[1])))
    monday = today - timedelta(days=today.weekday())
    weekdays = list(_WEEKDAY_RE.finditer(text))
    for match in weekdays:
        days |= _weekday(_WEEKDAYS[match[1] or match[2]], match[3], monday, today)
    if not weekdays:
        # On a Wednesday "last weekend" is the one just gone.
        first = 5 if re.search(r"\b(?:cuoi tuan|weekend)\b", text) else 0
        for pattern, weeks in (
            (r"\b(?:tuan truoc|tuan vua roi|tuan qua|last week(?:end)?)\b", -1),
            (r"\b(?:tuan nay|this week(?:end)?)\b", 0),
            (r"\b(?:tuan sau|tuan toi|next week(?:end)?)\b", 1),
        ):
            if re.search(pattern, text):
                start = monday + timedelta(weeks=weeks)
                days |= {start + timedelta(days=n) for n in range(first, 7)}
    for match in _MONTH_RE.finditer(text):
        days |= _month(match[1], match[2], today)
    return days


def _number(word: str) -> int:
    return int(word) if word.isdigit() else _NUMBERS[word]


def _weekday(day: int, which: str | None, monday: date, today: date) -> set[date]:
    this_week = monday + timedelta(days=day)
    past = this_week if this_week < today else this_week - timedelta(weeks=1)
    coming = this_week if this_week >= today else this_week + timedelta(weeks=1)
    if which == "tuan truoc":
        return {this_week - timedelta(weeks=1)}
    if which in ("tuan sau", "tuan toi"):
        return {this_week + timedelta(weeks=1)}
    if which == "tuan nay":
        return {this_week}
    if which in ("vua roi", "vua qua", "truoc"):
        return {past}
    if which in ("nay", "toi"):
        return {coming}
    return {past, coming}


def _month(part: str | None, name: str, today: date) -> set[date]:
    index = today.year * 12 + today.month - 1
    if name in ("nay", "truoc", "sau"):
        # "tháng sau" is next month; June is "tháng sáu", folded the same. Nearly
        # everyone says "tháng sáu" for a month far away, so look at both.
        months = {index + {"nay": 0, "truoc": -1, "sau": 1}[name]}
        if name == "sau":
            months.add(_nearest_month(6, index))
    else:
        special = {"gieng": 1, "chap": 12, "muoi mot": 11, "muoi hai": 12}
        number = special.get(name) or _number(name)
        if not 1 <= number <= 12:
            return set()
        months = {_nearest_month(number, index)}
    first_day, last_day = {
        "dau": (1, 10),
        "giua": (11, 20),
        "cuoi": (21, 31),
        None: (1, 31),
    }[part]
    return {
        day
        for month in months
        for n in range(31)
        if (day := date(month // 12, month % 12 + 1, 1) + timedelta(days=n)).month
        == month % 12 + 1
        and first_day <= day.day <= last_day
    }


def _nearest_month(number: int, index: int) -> int:
    """The month with this number closest to now, within half a year."""
    return index + (number - 1 - index + 5) % 12 - 5


# "Đôi giày ở kệ" and "Đôi giày ở tủ" say where one thing is: what comes before
# these words names the thing, what comes after may have changed.
_PLACE_RE = re.compile(
    r"\s(?:đang |được |để |cất |treo |nằm )*(?:ở|trong|trên|dưới|sau|cạnh)\s"
)
_VALUE_RE = re.compile(r"\s(?:tên )?là\s")
_MOVED_RE = re.compile(r"\s(?:dời|đổi|chuyển|hoãn|lùi)\s")
_PLAN_RE = re.compile(
    r"\s(?:dời|đổi|chuyển|hoãn|lùi|diễn ra|bắt đầu|vào|lúc|ngày|sẽ)\s"
)
_ONLY_ONE_RE = re.compile(r"\b(?:nhất|yêu thích|chủ nhiệm|hiện tại|bây giờ)\b")


def outdated_ids(memories: Iterable[MemoryRecord]) -> set[str]:
    """Memories that a newer one about the same thing has replaced.

    Extraction names what a new memory replaces, but it can miss one. This only
    covers sentences that can hold one value at a time: where an object is, a
    favourite, the class teacher, a plan that moved. Two hobbies both stay.
    """
    newest: dict[tuple[str, str], MemoryRecord] = {}
    outdated: set[str] = set()
    for memory in sorted(memories, key=lambda m: m.updated_at, reverse=True):
        subject = _single_subject(memory)
        if subject is None:
            continue
        key = (memory.kind, f"{(memory.name or '').casefold()}|{subject}")
        newer = newest.setdefault(key, memory)
        if newer is memory:
            continue
        if memory.kind != "event" or _MOVED_RE.search(newer.text.casefold()):
            outdated.add(memory.id)
    return outdated


def _single_subject(memory: MemoryRecord) -> str | None:
    text = unicodedata.normalize("NFC", memory.text).casefold()
    if memory.kind == "object":
        match = _PLACE_RE.search(text)
    elif memory.kind == "event":
        match = _PLAN_RE.search(text)
    elif memory.kind in ("preference", "profile", "fact"):
        match = _VALUE_RE.search(text)
        if match and not _ONLY_ONE_RE.search(text[: match.start()]):
            return None
    else:
        return None
    if not match:
        return None
    subject = text[: match.start()].strip()
    # "Người dùng ở ..." names nothing in particular.
    return (
        subject if any(t not in STOPWORDS for t in TOKEN_RE.findall(subject)) else None
    )


def keyword_ranking(
    query: str,
    memories: Sequence[MemoryRecord],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> tuple[list[MemoryRecord], float]:
    """BM25 over memory text; keeps hits close to the best keyword match.

    Also says how much of the question the best hit covers (0 to 1): sharing
    one common word is weak evidence, sharing all of them is strong.
    """
    wanted = query_terms(query)
    if not wanted:
        return [], 0.0
    documents = [
        tokens_of(" ".join((memory.text, *memory.entities))) for memory in memories
    ]
    count = len(documents)
    average_length = sum(len(doc) for doc in documents) / count or 1.0
    frequency = Counter(term for doc in documents for term in set(doc))
    idf = {
        term: weight
        * math.log(1 + (count - frequency[term] + 0.5) / (frequency[term] + 0.5))
        for term, weight in wanted.items()
    }
    # Pairs are a bonus: a question rarely repeats the memory word for word.
    askable = sum(idf[term] for term in wanted if "_" not in term and wanted[term] == 1)

    scored: list[tuple[float, MemoryRecord]] = []
    for memory, doc in zip(memories, documents):
        terms = Counter(doc)
        matched = wanted.keys() & terms.keys()
        score = sum(
            idf[term]
            * terms[term]
            * (k1 + 1)
            / (terms[term] + k1 * (1 - b + b * len(doc) / average_length))
            for term in matched
        )
        if score > 0:
            scored.append((score, memory))
    if not scored:
        return [], 0.0
    scored.sort(key=lambda item: item[0], reverse=True)
    best, top = scored[0]
    found = wanted.keys() & set(tokens_of(" ".join((top.text, *top.entities))))
    coverage = sum(idf[term] for term in found) / askable if askable else 1.0
    return [
        memory for score, memory in scored if score >= best * KEYWORD_MIN_RELATIVE_SCORE
    ], min(coverage, 1.0)
