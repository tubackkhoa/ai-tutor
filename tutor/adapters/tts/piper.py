from __future__ import annotations

import gc
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tutor.domain.speech_text import clean_for_tts


class PiperTTS:
    """Streaming English Piper ONNX text-to-speech."""

    def __init__(
        self,
        *,
        english_voice: Path,
    ) -> None:
        self._voice_path = english_voice
        self.model_path = english_voice
        self._active_language: str | None = None
        self._voice: Any | None = None
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()
        self._sample_rate: int | None = None

    @property
    def name(self) -> str:
        return "Piper ONNX"

    @property
    def sample_rate(self) -> int:
        if self._sample_rate is None:
            voice = self._get_voice()
            self._sample_rate = int(voice.config.sample_rate)
        return self._sample_rate

    def warmup(self) -> None:
        _ = self.sample_rate

    def stream_pcm16(self, text: str) -> Iterator[bytes]:
        text = clean_for_tts(text)
        if not text:
            return
        with self._generation_lock:
            voice = self._get_voice()
            for chunk in voice.synthesize(text):
                data = chunk.audio_int16_bytes
                if data:
                    yield data

    def _get_voice(self) -> Any:
        if self._voice is not None and self._active_language == "en":
            return self._voice

        with self._load_lock:
            if self._voice is not None and self._active_language == "en":
                return self._voice

            if not self._voice_path.exists():
                raise RuntimeError(
                    f"Missing English Piper voice model: {self._voice_path}"
                )

            from piper import PiperVoice

            if self._voice is not None:
                del self._voice
                self._voice = None
                gc.collect()

            self._voice = PiperVoice.load(str(self._voice_path))
            self._active_language = "en"
        return self._voice
