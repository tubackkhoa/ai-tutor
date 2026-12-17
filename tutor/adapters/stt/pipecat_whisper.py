from __future__ import annotations

import asyncio
import logging
import platform
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import ScoredTranscript

logger = logging.getLogger(__name__)

NO_SPEECH_PROB = 0.4
# Hotword only: a sentence-long initial_prompt was echoed back as the
# transcript on short or unclear (child) speech and raised child-speech WER
# from 12.5% to 20.8% (2026-12-16).
HOTWORDS = "DORA"


class PipecatWhisperSTT:
    """Multilingual local STT backed by Pipecat's Whisper service."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "auto",
        service_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._model_path = model_path
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._service_factory = service_factory
        self._service: Any | None = None
        self._load_lock = threading.Lock()
        self._decode_lock = threading.Lock()

    def warmup(self) -> None:
        self._get_service()

    async def transcribe(self, wav_path: Path) -> str:
        audio = await asyncio.to_thread(read_16khz_pcm16, wav_path)
        service = self._service or await asyncio.to_thread(self._get_service)

        from pipecat.frames.frames import ErrorFrame, TranscriptionFrame

        transcripts: list[str] = []
        async for frame in service.run_stt(audio):
            if isinstance(frame, ErrorFrame):
                raise ProviderUnavailableError(frame.error)
            if isinstance(frame, TranscriptionFrame):
                transcripts.append(frame.text.strip())
        return " ".join(text for text in transcripts if text).strip()

    async def transcribe_scored(self, wav_path: Path) -> ScoredTranscript:
        """Same decode as Pipecat's run_stt, keeping Whisper's avg_logprob."""
        service = self._service or await asyncio.to_thread(self._get_service)
        model = getattr(service, "_model", None)
        language = None if self._language == "auto" else self._language
        if model is None or not hasattr(model, "transcribe"):
            text = await self.transcribe(wav_path)
            return ScoredTranscript(text=text, language=language)

        audio = await asyncio.to_thread(read_16khz_pcm16, wav_path)
        waveform = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0

        def decode() -> list[Any]:
            with self._decode_lock:
                segments, _ = model.transcribe(
                    waveform, language=language, hotwords=HOTWORDS
                )
                return list(segments)

        segments = [
            segment
            for segment in await asyncio.to_thread(decode)
            if segment.no_speech_prob < NO_SPEECH_PROB
        ]
        text = " ".join(segment.text.strip() for segment in segments).strip()
        weights = [max(len(segment.text.strip()), 1) for segment in segments]
        confidence = (
            float(np.average([s.avg_logprob for s in segments], weights=weights))
            if segments
            else None
        )
        return ScoredTranscript(text=text, language=language, confidence=confidence)

    def _get_service(self) -> Any:
        if self._service is not None:
            return self._service

        with self._load_lock:
            if self._service is None:
                self._service = (
                    self._service_factory()
                    if self._service_factory is not None
                    else self._create_service()
                )
        return self._service

    def _create_service(self) -> Any:
        if not self._model_path.exists():
            raise RuntimeError(
                "Missing multilingual faster-whisper model: " f"{self._model_path}"
            )

        _allow_faster_whisper_without_mlx()
        from pipecat.services.whisper.stt import WhisperSTTService
        from pipecat.transcriptions.language import Language

        language = {
            "auto": None,
            "en": Language.EN,
            "vi": Language.VI,
        }[self._language]
        return WhisperSTTService(
            device=self._device,
            compute_type=self._compute_type,
            sample_rate=16_000,
            settings=WhisperSTTService.Settings(
                model=str(self._model_path),
                language=language,
                no_speech_prob=NO_SPEECH_PROB,
                hotwords=HOTWORDS,
            ),
        )


def _allow_faster_whisper_without_mlx() -> None:
    """Avoid Pipecat's eager optional MLX import on headless macOS."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return
    try:
        import mlx.core  # noqa: F401
    except Exception:  # noqa: BLE001 - optional accelerator probe
        logger.debug("MLX is unavailable; using Faster Whisper on CPU.")
        sys.modules.setdefault("mlx_whisper", ModuleType("mlx_whisper"))
