from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from tutor.ports.language_id import LanguageIdentifier
from tutor.ports.stt import ScoredTranscript, SpeechToText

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
        preload: bool = False,
    ) -> None:
        if fallback_language not in providers:
            raise ValueError(f"No STT provider for fallback {fallback_language!r}.")
        self._identifier = identifier
        self._providers = dict(providers)
        self._min_confidence = min_confidence
        self._fallback_language = fallback_language
        self._preload = preload

    def warmup(self) -> None:
        self._identifier.warmup()
        # By default STT providers stay lazy so only languages actually used
        # consume RAM. Preloading moves each engine's load (Parakeet: ~8 s on
        # 2 vCPUs) from the child's first turn in that language to startup.
        if self._preload:
            for provider in self._providers.values():
                warmup = getattr(provider, "warmup", None)
                if warmup is not None:
                    warmup()

    async def transcribe(self, wav_path: Path) -> str:
        return (await self.transcribe_scored(wav_path)).text

    async def transcribe_scored(self, wav_path: Path) -> ScoredTranscript:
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
        provider = self._providers[language]
        scored = getattr(provider, "transcribe_scored", None)
        result = (
            await scored(wav_path)
            if scored is not None
            else ScoredTranscript(text=await provider.transcribe(wav_path))
        )
        return replace(
            result,
            language=language,
            language_confidence=detected.confidence,
        )
