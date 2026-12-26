from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class VisionImage:
    data: str
    mime_type: str = "image/jpeg"


class StreamingVisionProvider(Protocol):
    @property
    def name(self) -> str: ...

    def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        images: Sequence[VisionImage],
    ) -> AsyncIterator[str]: ...

    async def is_available(self) -> bool: ...

    async def close(self) -> None: ...
