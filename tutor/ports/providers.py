from typing import Protocol

from tutor.ports.audio import AudioProcessor
from tutor.ports.llm import StreamingChatModel
from tutor.ports.stt import SpeechToText
from tutor.ports.tts import StreamingTextToSpeech
from tutor.ports.vision import StreamingVisionProvider


class ProviderSet(Protocol):
    audio: AudioProcessor
    stt: SpeechToText
    llm: StreamingChatModel
    vision: StreamingVisionProvider
    tts: StreamingTextToSpeech

    async def warmup(self) -> None: ...

    async def close(self) -> None: ...
