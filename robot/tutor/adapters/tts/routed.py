"""Route each sentence to the cloned voice or to Piper by its language.

A WebSocket turn advertises one ``tts_start.sample_rate``, so cloned audio is
resampled to the fallback voice's rate (Piper: 22.05 kHz). Used when the
cloned voice should speak only some languages, e.g. Vietnamese with VieNeu v3
Nano while Piper keeps clear English on the 2 GB device. A Turbo profile speaks
both languages and skips this router.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable

import numpy as np

from tutor.domain.language import SupportedLanguage, detect_language
from tutor.domain.speech_text import clean_for_tts
from tutor.ports.tts import StreamingTextToSpeech, VoiceStyle, speak


class LanguageRoutedTTS:
    def __init__(
        self,
        *,
        clone: StreamingTextToSpeech,
        fallback: StreamingTextToSpeech,
        clone_languages: Iterable[SupportedLanguage],
    ) -> None:
        self._clone = clone
        self._fallback = fallback
        self._clone_languages = frozenset(clone_languages)

    @property
    def name(self) -> str:
        languages = "+".join(sorted(self._clone_languages))
        return f"{self._clone.name} for {languages}; {self._fallback.name} otherwise"

    @property
    def sample_rate(self) -> int:
        return self._fallback.sample_rate

    @property
    def speaks_styles(self) -> bool:
        return bool(getattr(self._clone, "speaks_styles", False))

    def warmup(self) -> None:
        self._fallback.warmup()
        self._clone.warmup()

    async def stream_pcm16(
        self, text: str, *, style: VoiceStyle = VoiceStyle.NORMAL
    ) -> AsyncIterator[bytes]:
        cleaned = clean_for_tts(text)
        if not cleaned:
            return
        if detect_language(cleaned) not in self._clone_languages:
            async for chunk in speak(self._fallback, cleaned, style):
                yield chunk
            return

        source_rate = self._clone.sample_rate
        target_rate = self.sample_rate
        if source_rate == target_rate:
            async for chunk in speak(self._clone, cleaned, style):
                yield chunk
            return

        resampler = PCM16Resampler(source_rate, target_rate)
        async for chunk in speak(self._clone, cleaned, style):
            converted = resampler.feed(chunk)
            if converted:
                yield converted
        tail = resampler.flush()
        if tail:
            yield tail


class PCM16Resampler:
    """Streaming mono PCM16 resampler: soxr when installed, else linear."""

    def __init__(self, source_rate: int, target_rate: int) -> None:
        self._ratio = target_rate / source_rate
        try:
            import soxr
        except ImportError:
            self._stream = None
        else:
            self._stream = soxr.ResampleStream(
                source_rate,
                target_rate,
                1,
                dtype="int16",
            )

    def feed(self, chunk: bytes) -> bytes:
        samples = np.frombuffer(chunk, dtype="<i2")
        if samples.size == 0:
            return b""
        if self._stream is not None:
            return (
                self._stream.resample_chunk(samples, last=False).astype("<i2").tobytes()
            )
        return _linear(samples, self._ratio)

    def flush(self) -> bytes:
        if self._stream is None:
            return b""
        tail = self._stream.resample_chunk(np.zeros(0, dtype=np.int16), last=True)
        return tail.astype("<i2").tobytes()


def _linear(samples: np.ndarray, ratio: float) -> bytes:
    count = max(1, round(samples.size * ratio))
    positions = np.linspace(0, samples.size - 1, count)
    resampled = np.interp(
        positions, np.arange(samples.size), samples.astype(np.float32)
    )
    return np.round(resampled).astype("<i2").tobytes()
