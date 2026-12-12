from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path

from tutor.adapters.audio.pyav import PyAVAudioProcessor
from tutor.adapters.mcp import MCPToolClient, load_mcp_servers
from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.pipecat_whisper import PipecatWhisperSTT
from tutor.adapters.stt.routed import LanguageRoutedSTT
from tutor.adapters.stt.sherpa_zipformer import SherpaZipformerSTT
from tutor.adapters.stt.whisper_language_id import WhisperLanguageIdentifier
from tutor.adapters.tts.pipecat_piper import PipecatPiperTTS
from tutor.config import Settings
from tutor.ports.llm import StreamingChatModel
from tutor.ports.stt import SpeechToText
from tutor.ports.tools import ToolClient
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
    memory_llm: StreamingChatModel | None = None
    tools: list[ToolClient] = field(default_factory=list)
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
        if self.memory_llm is not None:
            await self.memory_llm.close()
        for tool in self.tools:
            await tool.close()


def build_local_providers(settings: Settings) -> LocalProviderSet:
    return LocalProviderSet(
        audio=PyAVAudioProcessor(),
        stt=build_stt(settings),
        llm=_build_llm(settings),
        vision=_build_vision(settings),
        tts=_build_tts(settings),
        memory_llm=_build_memory_llm(settings),
        tools=build_tool_clients(settings),
    )


def build_tool_clients(settings: Settings) -> list[ToolClient]:
    """One MCP client per server in MCP_CONFIG; servers start on first use."""
    if not settings.tool_workflows or settings.mcp_config is None:
        return []
    try:
        servers = load_mcp_servers(settings.mcp_config)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("MCP config %s ignored: %s", settings.mcp_config, exc)
        return []
    return [MCPToolClient(server) for server in servers]


def build_stt(settings: Settings) -> SpeechToText:
    identifier = WhisperLanguageIdentifier(
        settings.lid_model,
        device="cpu",
        compute_type=settings.lid_compute_type,
    )
    return LanguageRoutedSTT(
        identifier=identifier,
        providers={
            "en": _build_stt_provider(
                settings.stt_engine_en,
                settings.stt_model_en,
                language="en",
                settings=settings,
            ),
            "vi": _build_stt_provider(
                settings.stt_engine_vi,
                settings.stt_model_vi,
                language="vi",
                settings=settings,
            ),
        },
        min_confidence=settings.lid_min_confidence,
        fallback_language=settings.default_language,
    )


def _build_stt_provider(
    engine: str,
    model_path: Path,
    *,
    language: str,
    settings: Settings,
) -> SpeechToText:
    if engine == "sherpa_zipformer":
        return SherpaZipformerSTT(
            model_path,
            num_threads=settings.sherpa_num_threads,
        )
    return PipecatWhisperSTT(
        model_path,
        device="cpu",
        compute_type=settings.stt_compute_type,
        language=language,
    )


def _build_tts(settings: Settings) -> StreamingTextToSpeech:
    return PipecatPiperTTS(
        voices={
            "en": settings.tts_voice_en,
            "vi": settings.tts_voice_vi,
        }
    )


def _build_llm(settings: Settings) -> StreamingChatModel:
    return OpenAICompatibleChatModel(
        base_url=settings.deepseek_base_url,
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        thinking_mode=settings.deepseek_thinking_mode,
    )


def _build_memory_llm(settings: Settings) -> StreamingChatModel | None:
    """Deterministic, JSON-sized completions for memory retain and reflect."""
    if settings.memory_reasoning != "llm" or not settings.deepseek_api_key:
        return None
    return OpenAICompatibleChatModel(
        base_url=settings.deepseek_base_url,
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=0.1,
        max_tokens=400,
        thinking_mode=settings.deepseek_thinking_mode,
    )


def _build_vision(settings: Settings) -> StreamingVisionProvider:
    return OpenAICompatibleVisionProvider(
        base_url=settings.deepseek_base_url,
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=0.35,
        max_tokens=settings.llm_max_tokens,
        thinking_mode=settings.deepseek_thinking_mode,
    )
