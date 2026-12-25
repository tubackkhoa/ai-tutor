from __future__ import annotations

import asyncio
import importlib.util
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
from tutor.adapters.stt.sherpa_offline import ENGINE_KINDS, SherpaOfflineSTT
from tutor.adapters.stt.whisper_language_id import WhisperLanguageIdentifier
from tutor.adapters.tts.chotu_onnx import ChotuOnnxTTS
from tutor.adapters.tts.pipecat_piper import PipecatPiperTTS
from tutor.adapters.tts.routed import LanguageRoutedTTS
from tutor.adapters.tts.vieneu_clone import VieneuCloneTTS, load_voice_profile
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
    safety_llm: StreamingChatModel | None = None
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
        if self.safety_llm is not None:
            await self.safety_llm.close()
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
        safety_llm=_build_safety_llm(settings),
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
    providers = {
        language: _build_stt_provider(
            getattr(settings, f"stt_engine_{language}"),
            getattr(settings, f"stt_model_{language}"),
            language=language,
            settings=settings,
        )
        for language in settings.spoken_languages
    }
    if len(providers) == 1:
        # One language needs no Whisper language ID: it saves its RAM and its
        # time on every turn (~0.5 s on a 2 vCPU server).
        return next(iter(providers.values()))
    identifier = WhisperLanguageIdentifier(
        settings.lid_model,
        device="cpu",
        compute_type=settings.lid_compute_type,
        cpu_threads=settings.lid_threads,
    )
    return LanguageRoutedSTT(
        identifier=identifier,
        providers=providers,
        min_confidence=settings.lid_min_confidence,
        fallback_language=settings.default_language,
        preload=settings.stt_preload,
    )


def _build_stt_provider(
    engine: str,
    model_path: Path,
    *,
    language: str,
    settings: Settings,
) -> SpeechToText:
    if engine in ENGINE_KINDS:
        return SherpaOfflineSTT(
            model_path,
            kind=ENGINE_KINDS[engine],
            language=language,
            num_threads=settings.sherpa_num_threads,
            max_chunk_seconds=settings.stt_max_chunk_seconds,
        )
    return PipecatWhisperSTT(
        model_path,
        device="cpu",
        compute_type=settings.stt_compute_type,
        language=language,
    )


def _build_tts(settings: Settings) -> StreamingTextToSpeech:
    piper = PipecatPiperTTS(
        voices={
            language: getattr(settings, f"tts_voice_{language}")
            for language in settings.spoken_languages
        },
        speakers={
            language: speaker
            for language in settings.spoken_languages
            if (speaker := getattr(settings, f"tts_speaker_{language}"))
        },
    )
    if settings.tts_engine == "chotu":
        built = _build_chotu_tts(settings)
    elif settings.tts_engine == "vieneu_clone":
        built = _build_clone_tts(settings)
    else:
        return piper
    if built is None:
        return piper
    clone, languages = built
    if set(settings.spoken_languages) <= set(languages):
        return clone
    return LanguageRoutedTTS(
        clone=clone,
        fallback=piper,
        clone_languages=languages,  # type: ignore[arg-type]
    )


def _build_chotu_tts(
    settings: Settings,
) -> tuple[StreamingTextToSpeech, tuple[str, ...]] | None:
    """The Chotu voice and its languages, or None (Piper keeps speaking)."""
    missing = [
        path
        for path in (
            settings.tts_chotu_model,
            settings.tts_chotu_model.with_name("vocab.json"),
            settings.tts_chotu_voice,
        )
        if not path.exists()
    ]
    if missing:
        logger.warning(
            "TTS_ENGINE=chotu but %s is missing; using Piper.",
            ", ".join(str(path) for path in missing),
        )
        return None
    english = settings.tts_chotu_english
    chotu = ChotuOnnxTTS(
        settings.tts_chotu_model,
        settings.tts_chotu_voice,
        threads=settings.tts_chotu_threads,
        styles=settings.tts_styles,
        english_accent=None if english == "code-switch" else english,  # type: ignore[arg-type]
    )
    return chotu, settings.tts_chotu_languages


# What each VieNeu model speaks clearly (round-trip STT WER, 2026-12-16):
# v3turbo en 8% / vi 4%; v3nano en 41% / vi 8%.
CLONE_LANGUAGES_BY_MODE: dict[str, tuple[str, ...]] = {
    "v3turbo": ("en", "vi"),
    "v3nano": ("vi",),
}


def _build_clone_tts(
    settings: Settings,
) -> tuple[StreamingTextToSpeech, tuple[str, ...]] | None:
    """The cloned voice and its languages, or None (Piper keeps speaking)."""
    profile = settings.tts_clone_profile
    if importlib.util.find_spec("vieneu") is None:
        logger.warning(
            "TTS_ENGINE=vieneu_clone but vieneu is not installed "
            "(pip install -r requirements-voice-clone.txt); using Piper."
        )
        return None
    if profile is None:
        logger.warning(
            "TTS_ENGINE=vieneu_clone without TTS_CLONE_PROFILE; using Piper."
        )
        return None
    try:
        voice = load_voice_profile(profile)
    except Exception as exc:  # noqa: BLE001 - any bad profile keeps Piper
        logger.warning("Cloned-voice profile unusable (%s); using Piper.", exc)
        return None
    languages = settings.tts_clone_languages or CLONE_LANGUAGES_BY_MODE[voice.mode]
    if voice.mode == "v3nano" and "en" in languages:
        logger.warning(
            "TTS_CLONE_LANGUAGES includes en, but %s is a VieNeu v3 Nano profile, "
            "which reads English unclearly. Enroll with --model v3turbo for "
            "English, or set TTS_CLONE_LANGUAGES=vi.",
            profile.name,
        )
    clone = VieneuCloneTTS(
        profile,
        threads=settings.tts_clone_threads,
        steps=settings.tts_clone_steps,
    )
    return clone, languages


def _build_safety_llm(settings: Settings) -> StreamingChatModel | None:
    """Short, deterministic classifier calls for ambiguous child-safety turns."""
    if not settings.safety_model_check or not settings.deepseek_api_key:
        return None
    return OpenAICompatibleChatModel(
        base_url=settings.deepseek_base_url,
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        timeout_seconds=settings.safety_timeout_seconds,
        temperature=0.0,
        max_tokens=40,
        thinking_mode="disabled",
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
