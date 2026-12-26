from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Protocol


class StreamingChatModel(Protocol):
    @property
    def name(self) -> str: ...

    def stream(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> AsyncIterator[str]: ...

    async def is_available(self) -> bool: ...

    async def close(self) -> None: ...
