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


# A turn this short with no Vietnamese signal ("ok", "yeah", a misheard
# fragment like "See you?") says little about the language being spoken.
SHORT_TURN_MAX_WORDS = 2


def conversation_language(
    text: str,
    previous_user_text: str | None,
    *,
    default: SupportedLanguage = "en",
) -> SupportedLanguage:
    """Reply language for a turn, keeping the conversation's language on short turns.

    A Vietnamese signal in the turn always wins. Otherwise a turn of at most
    ``SHORT_TURN_MAX_WORDS`` words follows the user's previous turn, so "ok"
    in a Vietnamese conversation is not answered in English.
    """
    if detect_language(text, default="en") == "vi":
        return "vi"
    words = _WORD_PATTERN.findall(unicodedata.normalize("NFC", text).casefold())
    has_previous = bool(previous_user_text and previous_user_text.strip())
    if has_previous and len(words) <= SHORT_TURN_MAX_WORDS:
        return detect_language(previous_user_text or "", default=default)
    return detect_language(text, default=default)


def language_name(language: SupportedLanguage) -> str:
    return "Vietnamese" if language == "vi" else "English"
