from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from tutor.domain.language import SupportedLanguage, detect_language
from tutor.domain.speech_text import clean_for_tts
from tutor.ports.errors import ProviderUnavailableError


class PipecatPiperTTS:
    """Bilingual local Piper synthesis through Pipecat TTS services."""

    def __init__(
        self,
        *,
        voices: dict[SupportedLanguage, Path],
        speakers: dict[SupportedLanguage, str] | None = None,
        service_factory: Callable[[SupportedLanguage, Path, int], Any] | None = None,
    ) -> None:
        self._voices = voices
        self._speakers = dict(speakers or {})
        self._service_factory = service_factory
        self._services: dict[SupportedLanguage, Any] = {}
        self._load_locks: dict[SupportedLanguage, threading.Lock] = {
            language: threading.Lock() for language in voices
        }
        self._sample_lock = threading.Lock()
        self._sample_rate: int | None = None

    @property
    def name(self) -> str:
        names = {"en": "English", "vi": "Vietnamese"}
        spoken = " + ".join(names[language] for language in self._voices)
        return f"Pipecat Piper ({spoken})"

    @property
    def sample_rate(self) -> int:
        if self._sample_rate is None:
            with self._sample_lock:
                if self._sample_rate is None:
                    self._sample_rate = _shared_sample_rate(self._voices)
        return self._sample_rate

    def warmup(self) -> None:
        for language in self._voices:
            self._get_service(language)

    async def stream_pcm16(self, text: str) -> AsyncIterator[bytes]:
        text = clean_for_tts(text)
        if not text:
            return

        language = detect_language(text)
        if language not in self._voices:
            # A single-language runtime reads stray words with its one voice.
            language = next(iter(self._voices))
        service = await asyncio.to_thread(self._get_service, language)

        from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame

        async for frame in service.run_tts(text, str(uuid.uuid4())):
            if isinstance(frame, ErrorFrame):
                raise ProviderUnavailableError(frame.error)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                yield frame.audio

    def _get_service(self, language: SupportedLanguage) -> Any:
        existing = self._services.get(language)
        if existing is not None:
            return existing

        with self._load_locks[language]:
            existing = self._services.get(language)
            if existing is None:
                path = self._voices[language]
                existing = (
                    self._service_factory(language, path, self.sample_rate)
                    if self._service_factory is not None
                    else self._create_service(language, path, self.sample_rate)
                )
                self._services[language] = existing
        return existing

    def _create_service(
        self,
        language: SupportedLanguage,
        voice_path: Path,
        sample_rate: int,
    ) -> Any:
        if not voice_path.exists():
            raise RuntimeError(f"Missing Piper voice model: {voice_path}")

        speaker = self._speakers.get(language)
        speaker_id = speaker_index(voice_path, speaker) if speaker else None

        from pipecat.services.piper.tts import PiperTTSService
        from pipecat.transcriptions.language import Language

        return PiperTTSService(
            download_dir=voice_path.parent,
            sample_rate=sample_rate,
            settings=PiperTTSService.Settings(
                voice=voice_path.stem,
                language=Language.EN if language == "en" else Language.VI,
                speaker_id=speaker_id,
            ),
        )


def speaker_index(voice_path: Path, speaker: str) -> int:
    """Index of ``speaker`` (a name in the voice's speaker_id_map, or an index)."""

    config_path = voice_path.with_suffix(voice_path.suffix + ".json")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    names: dict[str, int] = data.get("speaker_id_map") or {}
    count = int(data.get("num_speakers") or 1)
    if speaker in names:
        return int(names[speaker])
    if speaker.isdigit() and int(speaker) < count:
        return int(speaker)
    raise ValueError(
        f"Speaker {speaker!r} is not in {voice_path.name}, which has "
        f"{count} speaker(s)"
    )


def _shared_sample_rate(
    voices: dict[SupportedLanguage, Path],
) -> int:
    sample_rates = {path: _voice_sample_rate(path) for path in voices.values()}
    unique_rates = set(sample_rates.values())
    if len(unique_rates) != 1:
        details = ", ".join(
            f"{language}={sample_rates[path]} Hz" for language, path in voices.items()
        )
        raise ValueError(
            "Piper voices must share one output sample rate because the "
            f"WebSocket turn advertises one rate ({details})."
        )
    return unique_rates.pop()


def _voice_sample_rate(voice_path: Path) -> int:
    config_path = voice_path.with_suffix(voice_path.suffix + ".json")
    if not config_path.exists():
        raise RuntimeError(f"Missing Piper voice config: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        return int(data["audio"]["sample_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Piper sample rate in {config_path}") from exc
