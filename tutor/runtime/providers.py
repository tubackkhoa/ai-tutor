from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from tutor.adapters.audio.pyav import PyAVAudioProcessor
from tutor.adapters.llm.ollama import OllamaChatModel
from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.faster_whisper import FasterWhisperSTT
from tutor.adapters.stt.openvino_whisper import OpenVINOWhisperSTT
from tutor.adapters.stt.sherpa_onnx_moonshine import SherpaOnnxMoonshineSTT
from tutor.adapters.tts.chatterbox_clone import ChatterboxClonedTTS
from tutor.adapters.tts.piper import PiperTTS
from tutor.adapters.tts.sherpa_pocket import SherpaPocketTTS
from tutor.adapters.vision.ollama import OllamaVisionProvider
from tutor.config import Settings
from tutor.ports.llm import StreamingChatModel
from tutor.ports.stt import SpeechToText
from tutor.ports.tts import StreamingTextToSpeech
from tutor.ports.vision import StreamingVisionProvider

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LocalProviderSet:
    audio: PyAVAudioProcessor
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
        audio=PyAVAudioProcessor(),
        stt=build_stt(settings),
        llm=_build_llm(settings),
        vision=_build_vision(settings),
        tts=_build_tts(settings),
    )


def build_stt(settings: Settings) -> SpeechToText:
    if settings.stt_engine == "sherpa_onnx":
        return SherpaOnnxMoonshineSTT(
            settings.project_root / settings.stt_model,
            num_threads=settings.stt_cpu_threads,
        )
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
    if settings.tts_engine == "sherpa_pocket":
        return SherpaPocketTTS(
            model_dir=settings.tts_sherpa_model,
            voice_audio=settings.voice_audio,
            num_threads=settings.tts_cpu_threads,
            num_steps=settings.tts_num_steps,
            max_reference_seconds=settings.tts_max_reference_seconds,
        )
    if settings.tts_engine == "chatterbox_nano":
        return ChatterboxClonedTTS(
            voice_audio=settings.voice_audio,
            device=settings.tts_device,
        )
    return PiperTTS(english_voice=settings.tts_voice_en)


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
