"""Tell whether someone asks if DORA knows who they are. Text only, no model."""

from __future__ import annotations

import re
import unicodedata

_ME = r"(?:mình|tôi|tớ|tao|em|con|cháu|anh|chị|cô|chú|bác|bố|mẹ)"
_FEATURE = r"(?:khuôn mặt|gương mặt|mặt|giọng nói|giọng|tiếng)"
_ASKS_WHO = tuple(
    re.compile(pattern)
    for pattern in (
        rf"\bnhận (?:ra|diện|biết|được)\b(?: được)?(?: ra)?(?: {_FEATURE})?(?: của)? (?:{_ME}|ai)\b",
        rf"\bnhận (?:ra|diện|biết|được)\b(?: được)? {_FEATURE}\b",
        rf"\b(?:{_ME}|đây) là ai\b",
        rf"\b(?:nhớ|biết|quen|nghe ra) {_FEATURE}(?: của)? {_ME}\b",
        rf"\b(?:nhớ|biết|quen) {_ME}(?: (?:không|chứ|chưa|à))?$",
        rf"\b(?:thấy|nhìn thấy)(?: {_FEATURE})?(?: của)? {_ME}(?: (?:không|chưa|chứ))?$",
        r"\b(?:là|phải|đúng) chủ nhân\b|\bchủ nhân của (?:bạn|dora|em|cậu) (?:là|tên)\b",
        rf"\bđăng ký\b.{{0,20}}\b{_FEATURE}\b",
        rf"(?<!của )\b{_ME} tên (?:là )?gì\b|\btên(?: của)? {_ME} là gì\b",
        r"\bai (?:đang|vừa) nói\b",
        r"\b(?:recogni[sz]e|remember|know) (?:me|my (?:voice|face))\b(?! \w+ing)",
        r"\bwho am i\b|\bwhat(?:'s| is) my name\b|\bdo you know who i am\b",
        r"\bcan you see (?:me|my face)$",
    )
)


def asks_who_they_are(text: str) -> bool:
    lowered = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    words = " ".join(re.sub(r"[^\w\s']", " ", lowered).split())
    return any(pattern.search(words) for pattern in _ASKS_WHO)
