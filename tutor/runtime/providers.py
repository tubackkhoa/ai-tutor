from __future__ import annotations

import asyncio
from dataclasses import dataclass

from tutor.adapters.audio.ffmpeg import FFmpegAudioProcessor
from tutor.adapters.llm.ollama import OllamaChatModel
from tutor.adapters.stt.parakeet import ParakeetSTT
from tutor.adapters.tts.chatterbox import ChatterboxTTS
from tutor.config import Settings


@dataclass(slots=True)
class LocalProviderSet:
    audio: FFmpegAudioProcessor
    stt: ParakeetSTT
    llm: OllamaChatModel
    tts: ChatterboxTTS

    async def warmup(self) -> None:
        await asyncio.to_thread(self.stt.warmup)
        await asyncio.to_thread(self.tts.warmup)

    async def close(self) -> None:
        await self.llm.close()


def build_local_providers(settings: Settings) -> LocalProviderSet:
    return LocalProviderSet(
        audio=FFmpegAudioProcessor(),
        stt=ParakeetSTT(settings.stt_model),
        llm=OllamaChatModel(
            base_url=settings.ollama_url,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            context_size=settings.llm_context_size,
            keep_alive=settings.llm_keep_alive,
        ),
        tts=ChatterboxTTS(settings.voice_audio),
    )
