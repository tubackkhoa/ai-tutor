"""Decide whether a voice transcript is meaningful enough to answer.

Noise, sound effects, and unclear audio can pass the browser VAD and come back
from STT as filler, loops, sound tags, or text the decoder itself doubts. DORA
stays quiet on those instead of answering something nobody said. Short real
answers ("yes", "không", "ừ") are kept: they carry meaning after a question.

Confidence is the decoder's mean token log-probability. Thresholds come from a
2026-12-16 calibration (real en/vi speech clean and noisy, child clips, and
noise-only clips): real Vietnamese speech never scored below -0.28 on
Gipformer, real English never below -1.0 on Whisper base.en.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MIN_CONFIDENCE: Mapping[str, float] = {"en": -1.0, "vi": -0.45}

# Hesitation sounds only; answers such as "yes", "no", "ừ", "có" are not here.
FILLERS = frozenset(
    {
        "uh",
        "uhh",
        "uhm",
        "um",
        "umm",
        "hmm",
        "hm",
        "mm",
        "mmm",
        "mhm",
        "er",
        "erm",
        "ah",
        "ahh",
        "eh",
        "ờ",
        "ơ",
        "ừm",
        "ưm",
        "à",
        "ạ",
        "hử",
        "ư",
    }
)

# Whole-transcript phrases Whisper invents on silence or noise.
HALLUCINATIONS = frozenset(
    {
        "thanks for watching",
        "thank you for watching",
        "thank you so much for watching",
        "please subscribe",
        "like and subscribe",
        "subscribe",
        "subtitles by the amara org community",
        "you",
        "hãy subscribe cho kênh ghiền mì gõ để không bỏ lỡ những video hấp dẫn",
        "cảm ơn các bạn đã theo dõi",
        "hẹn gặp lại các bạn trong những video tiếp theo",
    }
)

# Bracketed captions ("[Music]", "(laughs)", "*cough*") or a bare caption word.
_SOUND_TAG = re.compile(r"^\s*[\[(*♪].*[\])*♪]\s*[.!]?\s*$")
SOUND_WORDS = frozenset(
    {
        "laughter",
        "laughs",
        "laughing",
        "applause",
        "music",
        "noise",
        "silence",
        "inaudible",
        "blank_audio",
        "cough",
        "coughing",
        "sigh",
        "sighs",
        "crying",
        "screaming",
    }
)
_ELONGATED = re.compile(r"(\w)\1{3,}")


@dataclass(frozen=True, slots=True)
class TranscriptVerdict:
    accepted: bool
    reason: str = "ok"


def assess_transcript(
    text: str,
    *,
    language: str | None = None,
    confidence: float | None = None,
    min_confidence: Mapping[str, float] = DEFAULT_MIN_CONFIDENCE,
) -> TranscriptVerdict:
    """Accept a transcript unless it is empty, noise-like, or doubted by STT."""
    stripped = text.strip()
    words = _words(stripped)
    if not words:
        return TranscriptVerdict(False, "no_words")
    if _has_foreign_script(stripped):
        return TranscriptVerdict(False, "foreign_script")
    if _SOUND_TAG.match(stripped) or (
        len(words) == 1 and words[0].strip("_") in SOUND_WORDS
    ):
        return TranscriptVerdict(False, "sound_tag")
    if " ".join(words) in HALLUCINATIONS:
        return TranscriptVerdict(False, "known_hallucination")
    if all(word in FILLERS for word in words):
        return TranscriptVerdict(False, "filler")
    if _is_loop(words):
        return TranscriptVerdict(False, "repetition")
    threshold = min_confidence.get(language or "")
    if confidence is not None and threshold is not None and confidence < threshold:
        return TranscriptVerdict(False, "low_confidence")
    return TranscriptVerdict(True)


def _words(text: str) -> list[str]:
    composed = unicodedata.normalize("NFC", text).lower()
    cleaned = "".join(
        " " if unicodedata.category(char)[0] in {"P", "S"} else char
        for char in composed
    )
    return [word for word in cleaned.split() if any(c.isalpha() for c in word)]


def _has_foreign_script(text: str) -> bool:
    """English and Vietnamese use Latin letters only."""
    return any(
        char.isalpha() and "LATIN" not in unicodedata.name(char, "") for char in text
    )


def _is_loop(words: list[str]) -> bool:
    if len(words) == 1:
        return bool(_ELONGATED.search(words[0]))
    if len(words) < 3:
        return False
    _, count = Counter(words).most_common(1)[0]
    return len(set(words)) <= 2 and count / len(words) >= 0.6
