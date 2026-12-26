from collections.abc import Sequence
from typing import Protocol

from tutor.ports.audio import AudioProcessor
from tutor.ports.llm import StreamingChatModel
from tutor.ports.stt import SpeechToText
from tutor.ports.tools import ToolClient
from tutor.ports.tts import StreamingTextToSpeech
from tutor.ports.vision import StreamingVisionProvider


class ProviderSet(Protocol):
    audio: AudioProcessor
    stt: SpeechToText
    llm: StreamingChatModel
    vision: StreamingVisionProvider
    tts: StreamingTextToSpeech
    # Optional low-temperature model for memory retain/reflect; None keeps
    # memory rule-based only.
    memory_llm: StreamingChatModel | None
    # Optional deterministic classifier for ambiguous child-safety turns; None
    # keeps the safety flow rule-based.
    safety_llm: StreamingChatModel | None
    # Optional tool servers (MCP) for voice-agent workflows; empty = no tools.
    tools: Sequence[ToolClient]

    async def warmup(self) -> None: ...

    async def close(self) -> None: ...
