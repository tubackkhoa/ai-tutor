from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import logging
from dataclasses import dataclass, field

from tutor.adapters.audio.ffmpeg import FFmpegAudioProcessor
from tutor.adapters.llm.ollama import OllamaChatModel
from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.faster_whisper import FasterWhisperSTT
from tutor.adapters.stt.openvino_whisper import OpenVINOWhisperSTT
from tutor.adapters.tts.chatterbox_clone import ChatterboxClonedTTS
from tutor.adapters.tts.piper import PiperTTS
from tutor.adapters.vision.ollama import OllamaVisionProvider
from tutor.config import Settings
from tutor.ports.llm import StreamingChatModel
from tutor.ports.stt import SpeechToText
from tutor.ports.tts import StreamingTextToSpeech
from tutor.ports.vision import StreamingVisionProvider

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LocalProviderSet:
    audio: FFmpegAudioProcessor
    stt: SpeechToText
    llm: StreamingChatModel
    vision: StreamingVisionProvider
    tts: StreamingTextToSpeech
    startup_errors: dict[str, str] = field(default_factory=dict)

    async def warmup(self) -> None:
        for name, provider in (("stt", self.stt), ("tts", self.tts)):
            try:
                await asyncio.to_thread(provider.warmup)
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.startup_errors[name] = message
                logger.exception("%s warmup failed", name.upper())

    async def close(self) -> None:
        await self.llm.close()
        await self.vision.close()


def build_local_providers(settings: Settings) -> LocalProviderSet:
    return LocalProviderSet(
        audio=FFmpegAudioProcessor(),
        stt=build_stt(settings),
        llm=_build_llm(settings),
        vision=_build_vision(settings),
        tts=_build_tts(settings),
    )


def build_stt(settings: Settings) -> SpeechToText:
    if settings.stt_engine == "faster_whisper":
        return FasterWhisperSTT(
            settings.project_root / settings.stt_model,
            device="cpu",
            compute_type=settings.stt_compute_type,
            cpu_threads=settings.stt_cpu_threads,
            language=settings.stt_language,
        )
    return OpenVINOWhisperSTT(
        settings.stt_model,
        model_dir=settings.openvino_model_dir,
        device=settings.openvino_device,
        language=settings.stt_language,
        fallback_language=settings.stt_fallback_language,
        max_new_tokens=settings.stt_max_new_tokens,
    )


def _build_tts(settings: Settings) -> StreamingTextToSpeech:
    if settings.tts_engine == "chatterbox_nano" or (
        settings.tts_engine == "auto"
        and settings.voice_audio.exists()
        and _chatterbox_tts_available()
    ):
        return ChatterboxClonedTTS(
            voice_audio=settings.voice_audio,
            device=settings.tts_device,
        )
    return PiperTTS(english_voice=settings.tts_voice_en)


def _chatterbox_tts_available() -> bool:
    try:
        importlib.metadata.version("chatterbox-tts")
    except importlib.metadata.PackageNotFoundError:
        return False
    return (
        importlib.util.find_spec("chatterbox.tts_turbo") is not None
        or importlib.util.find_spec("chatterbox.tts") is not None
    )


def _build_llm(settings: Settings) -> StreamingChatModel:
    if settings.llm_provider == "ollama":
        return OllamaChatModel(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            context_size=settings.llm_context_size,
            keep_alive=settings.llm_keep_alive,
        )
    return OpenAICompatibleChatModel(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        thinking_mode=_thinking_mode(
            settings.llm_thinking_mode,
            settings.llm_base_url,
            settings.llm_model,
        ),
    )


def _build_vision(settings: Settings) -> StreamingVisionProvider:
    if settings.vision_provider == "ollama":
        return OllamaVisionProvider(
            base_url=settings.vision_base_url,
            model=settings.vision_model,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=0.35,
            max_tokens=180,
            context_size=4096,
            keep_alive=settings.llm_keep_alive,
        )
    return OpenAICompatibleVisionProvider(
        base_url=settings.vision_base_url,
        model=settings.vision_model,
        api_key=settings.vision_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=0.35,
        max_tokens=180,
        thinking_mode=_thinking_mode(
            settings.vision_thinking_mode,
            settings.vision_base_url,
            settings.vision_model,
        ),
    )


def _thinking_mode(
    configured: str,
    base_url: str,
    model: str,
) -> str | None:
    if configured != "auto":
        return configured
    if "deepseek" in base_url.lower() or model.lower().startswith("deepseek"):
        return "disabled"
    return None
