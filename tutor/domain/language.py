from __future__ import annotations

import re
import unicodedata
from typing import Literal

SupportedLanguage = Literal["en", "vi"]

VIETNAMESE_CHARACTERS = frozenset(
    "ăâđêôơư" "àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệ" "ìíỉĩịòóỏõọồốổỗộờớởỡợ" "ùúủũụừứửữựỳýỷỹỵ"
)

VIETNAMESE_WORDS = frozenset(
    {
        "anh",
        "ban",
        "bao",
        "biet",
        "cai",
        "cam",
        "chao",
        "chua",
        "chung",
        "con",
        "cua",
        "dang",
        "day",
        "de",
        "den",
        "duoc",
        "gi",
        "giup",
        "hom",
        "khong",
        "khoe",
        "lam",
        "mau",
        "minh",
        "mot",
        "muon",
        "nay",
        "nao",
        "nhu",
        "nhung",
        "noi",
        "no",
        "on",
        "phai",
        "rat",
        "roi",
        "sao",
        "thay",
        "thi",
        "thich",
        "toi",
        "trong",
        "va",
        "vang",
        "ve",
        "vi",
        "voi",
        "xin",
    }
)

_WORD_PATTERN = re.compile(r"[^\W\d_]+", re.UNICODE)


def normalize_language(value: str, *, allow_auto: bool = False) -> str:
    normalized = value.strip().lower().replace("_", "-")
    if normalized in {"en", "en-us", "en-gb"}:
        return "en"
    if normalized in {"vi", "vi-vn"}:
        return "vi"
    if allow_auto and normalized == "auto":
        return "auto"
    allowed = "'en', 'vi', or 'auto'" if allow_auto else "'en' or 'vi'"
    raise ValueError(f"Language must be {allowed} (received {value!r})")


def detect_language(
    text: str, *, default: SupportedLanguage = "en"
) -> SupportedLanguage:
    """Choose the dominant supported language using deterministic local signals."""
    normalized = unicodedata.normalize("NFC", text).casefold()
    if not normalized.strip():
        return default

    vietnamese_characters = sum(char in VIETNAMESE_CHARACTERS for char in normalized)
    words = _WORD_PATTERN.findall(normalized)
    vietnamese_words = sum(word in VIETNAMESE_WORDS for word in words)

    if vietnamese_characters:
        return "vi"
    if vietnamese_words >= 2:
        return "vi"
    if len(words) <= 3 and vietnamese_words:
        return "vi"
    return default


def language_name(language: SupportedLanguage) -> str:
    return "Vietnamese" if language == "vi" else "English"
