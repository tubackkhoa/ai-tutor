from __future__ import annotations

import re
import unicodedata

NON_TTS_PREFIXES = ("giải thích:", "explanation:")
BLOCKED_SPEECH_PATTERN = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
    r"ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩị"
    r"òóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)


def normalize_transcript(text: str) -> str:
    """Remove decoder loops without changing the spoken meaning."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r",\s*([!?])", r"\1", text)
    text = re.sub(r"([!?])\s*,", r"\1", text)
    text = re.sub(r"\b(\w+)(?:\s+\1\b){2,}", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_for_tts(text: str) -> str:
    """Convert LLM output into text safe for the English TTS voice."""
    if not text:
        return ""

    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`~>#]", "", text)
    text = unicodedata.normalize("NFKC", text)
    if BLOCKED_SPEECH_PATTERN.search(text):
        return ""
    letters = [character for character in text if character.isalpha()]
    ascii_letters = sum(ord(character) < 128 for character in letters)
    if letters and ascii_letters / len(letters) < 0.5:
        return ""
    text = "".join(
        character
        for character in text
        if character.isalnum() or character.isspace() or character in ".,!?;:'\"-"
    )
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_speech_for_tts(text: str) -> str:
    """Keep screen-only explanations out of the spoken stream."""
    lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith(NON_TTS_PREFIXES):
            continue

        lines.append(stripped)

    return clean_for_tts(" ".join(lines))


def extract_english_for_tts(text: str) -> str:
    """Compatibility alias for the former English-only speech filter."""
    return extract_speech_for_tts(text)
