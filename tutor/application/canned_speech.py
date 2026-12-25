"""Speech for a few fixed sentences, synthesized once so they start at once."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterable

from tutor.domain.speech_text import clean_for_tts
from tutor.ports.tts import StreamingTextToSpeech, VoiceStyle, speak

logger = logging.getLogger(__name__)


class CannedSpeech:
    """Shared by all profiles; a sentence that failed is synthesized as usual."""

    def __init__(self, tts: StreamingTextToSpeech, sentences: Iterable[str]) -> None:
        self._tts = tts
        self._sentences = tuple(sentences)
        self._pcm: dict[str, tuple[bytes, ...]] = {}

    async def warmup(self) -> None:
        for sentence in self._sentences:
            text = clean_for_tts(sentence)
            try:
                chunks = [chunk async for chunk in self._tts.stream_pcm16(text)]
            except Exception as exc:  # noqa: BLE001 - provider boundaries vary
                logger.warning("Preparing speech failed: %s", type(exc).__name__)
                return
            if any(chunks):
                self._pcm[text] = tuple(chunks)

    async def stream_pcm16(
        self, text: str, style: VoiceStyle = VoiceStyle.NORMAL
    ) -> AsyncIterator[bytes]:
        """The fixed sentences are always said calmly, whatever ``style`` is."""
        ready = self._pcm.get(text)
        if ready is not None:
            for chunk in ready:
                yield chunk
            return
        async for chunk in speak(self._tts, text, style):
            yield chunk
