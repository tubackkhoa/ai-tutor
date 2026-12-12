from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

from tutor.ports.language_id import LanguageIdentifier
from tutor.ports.stt import SpeechToText

logger = logging.getLogger(__name__)


class LanguageRoutedSTT:
    """Identify a language first, then transcribe with one supported STT."""

    def __init__(
        self,
        *,
        identifier: LanguageIdentifier,
        providers: Mapping[str, SpeechToText],
        min_confidence: float = 0.55,
        fallback_language: str = "en",
    ) -> None:
        if fallback_language not in providers:
            raise ValueError(f"No STT provider for fallback {fallback_language!r}.")
        self._identifier = identifier
        self._providers = dict(providers)
        self._min_confidence = min_confidence
        self._fallback_language = fallback_language

    def warmup(self) -> None:
        # STT providers stay lazy so only languages actually used consume RAM.
        self._identifier.warmup()

    async def transcribe(self, wav_path: Path) -> str:
        detected = await self._identifier.identify(wav_path)
        language = detected.language
        # The browser VAD already decided this is speech; an unsure language
        # guess goes to the fallback engine instead of silently dropping the
        # turn. Whisper's no-speech filter still rejects non-speech audio.
        if (
            detected.confidence < self._min_confidence
            or language not in self._providers
        ):
            language = self._fallback_language
        logger.debug(
            "LID %s:%.2f -> %s STT",
            detected.language,
            detected.confidence,
            language,
        )
        return await self._providers[language].transcribe(wav_path)

    async def transcribe_as(self, wav_path: Path, language: str) -> str:
        """Transcribe in a known language (a Vietnamese-only agent, say)."""
        if language not in self._providers:
            return await self.transcribe(wav_path)
        return await self._providers[language].transcribe(wav_path)
