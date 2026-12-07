from __future__ import annotations

import re
import unicodedata

NON_TTS_PREFIXES = ("giải thích:", "explanation:")


def clean_for_tts(text: str) -> str:
    """Convert LLM output into clean text for the English TTS voice."""
    if not text:
        return ""

    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`~>#]", "", text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[^\x20-\x7E]", " ", text)
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_english_for_tts(text: str) -> str:
    """Keep screen-only explanations out of the English TTS stream."""
    lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith(NON_TTS_PREFIXES):
            continue

        lines.append(stripped)

    return clean_for_tts(" ".join(lines))
