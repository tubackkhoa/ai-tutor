from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from tutor.ports.language_id import LanguageIdentifier
from tutor.ports.stt import SpeechToText


class LanguageRoutedSTT:
    """Identify a language first, then transcribe with one supported STT."""

    def __init__(
        self,
        *,
        identifier: LanguageIdentifier,
        providers: Mapping[str, SpeechToText],
        min_confidence: float = 0.55,
    ) -> None:
        self._identifier = identifier
        self._providers = dict(providers)
        self._min_confidence = min_confidence

    def warmup(self) -> None:
        # STT providers stay lazy so only languages actually used consume RAM.
        self._identifier.warmup()

    async def transcribe(self, wav_path: Path) -> str:
        detected = await self._identifier.identify(wav_path)
        if detected.confidence < self._min_confidence:
            return ""

        provider = self._providers.get(detected.language)
        if provider is None:
            return ""
        return await provider.transcribe(wav_path)
