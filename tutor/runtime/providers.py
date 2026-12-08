from __future__ import annotations

import asyncio
import importlib.util
import logging
from dataclasses import dataclass

from tutor.adapters.audio.ffmpeg import FFmpegAudioProcessor
from tutor.adapters.llm.ollama import OllamaChatModel
from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.faster_whisper import FasterWhisperSTT
from tutor.adapters.stt.parakeet import ParakeetSTT
from tutor.adapters.stt.qwen3_asr import Qwen3ASR
from tutor.adapters.stt.whisper_mlx import MLXWhisperSTT
from tutor.adapters.tts.chatterbox import ChatterboxTTS
from tutor.adapters.tts.chatterbox_mlx import ChatterboxMLXTTS
from tutor.adapters.vision.ollama import OllamaVisionProvider
from tutor.config import Settings
from tutor.ports.llm import StreamingChatModel
from tutor.ports.stt import SpeechToText
from tutor.ports.tts import StreamingTextToSpeech
from tutor.ports.vision import StreamingVisionProvider

logger = logging.getLogger(__name__)
PORTABLE_STT_MODEL = "large-v3-turbo"


@dataclass(slots=True)
class LocalProviderSet:
    audio: FFmpegAudioProcessor
    stt: SpeechToText
    llm: StreamingChatModel
    vision: StreamingVisionProvider
    tts: StreamingTextToSpeech

    async def warmup(self) -> None:
        await asyncio.to_thread(self.stt.warmup)
        await asyncio.to_thread(self.tts.warmup)

    async def close(self) -> None:
        await self.llm.close()
        await self.vision.close()


def build_local_providers(settings: Settings) -> LocalProviderSet:
    return LocalProviderSet(
        audio=FFmpegAudioProcessor(),
        stt=_build_stt(settings),
        llm=_build_llm(settings),
        vision=_build_vision(settings),
        tts=_build_tts(settings),
    )


def _build_stt(settings: Settings) -> SpeechToText:
    model_name = settings.stt_model.lower()
    if "parakeet" in model_name:
        if not _module_available("mlx_audio"):
            return _portable_stt(settings, requested=settings.stt_model)
        return ParakeetSTT(settings.stt_model)
    if "qwen3-asr" in model_name or "qwen3_asr" in model_name:
        if not _module_available("mlx_audio"):
            return _portable_stt(settings, requested=settings.stt_model)
        return Qwen3ASR(
            settings.stt_model,
            language=settings.stt_language,
            hotwords=settings.stt_hotwords,
        )
    if "mlx-community/whisper" in model_name:
        if not _module_available("mlx_whisper"):
            return _portable_stt(settings, requested=settings.stt_model)
        return MLXWhisperSTT(
            settings.stt_model,
            language=settings.stt_language,
        )
    return _portable_stt(settings, requested=settings.stt_model)


def _portable_stt(settings: Settings, *, requested: str) -> FasterWhisperSTT:
    if requested != PORTABLE_STT_MODEL:
        logger.warning(
            "Optional STT runtime for %r is unavailable; falling back to %s.",
            requested,
            PORTABLE_STT_MODEL,
        )
    return FasterWhisperSTT(
        PORTABLE_STT_MODEL,
        device=settings.stt_device,
        compute_type=settings.stt_compute_type,
        language=settings.stt_language,
        hotwords=settings.stt_hotwords,
    )


def _build_tts(settings: Settings) -> StreamingTextToSpeech:
    if _module_available("chatterbox.tts_turbo"):
        return ChatterboxTTS(
            settings.voice_audio,
            device=settings.tts_device,
        )
    if _module_available("chatterbox.tts_turbo_mlx"):
        return ChatterboxMLXTTS(settings.voice_audio)
    return ChatterboxTTS(
        settings.voice_audio,
        device=settings.tts_device,
    )


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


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
