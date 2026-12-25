from collections.abc import AsyncIterator
from typing import Protocol


class StreamingTextToSpeech(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    def warmup(self) -> None: ...

    def stream_pcm16(self, text: str) -> AsyncIterator[bytes]: ...
