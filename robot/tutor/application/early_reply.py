"""A reply the model starts before DORA knows whether it may be used.

Whether a turn counts (the browser's commit) and whether it is safe (the safety
flow) are decided while the model already works. The reply is held here, unseen,
and handed over only for exactly the request DORA would send once both are
decided. Any difference, such as safety guidance, throws it away. Its tools wait
for the same moment, so a dropped reply has done nothing but cost tokens.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from tutor.application.conversation_orchestrator import PreparedConversation

logger = logging.getLogger(__name__)

_STREAM_END = object()


@dataclass(frozen=True, slots=True)
class _StreamFailure:
    error: Exception


class DeltaStream:
    """Run one model stream in its own task so any task can read it.

    The look probe reads the opening in the turn task and the producer task
    reads the rest; the provider's HTTP stream is still opened, iterated, and
    closed by a single task.
    """

    def __init__(
        self,
        source: AsyncIterator[str],
        on_first: Callable[[], None] = lambda: None,
    ) -> None:
        self._on_first = on_first
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._done = False
        self._failure: Exception | None = None
        self.failed = False
        self._task = asyncio.create_task(self._pump(source))

    async def _pump(self, source: AsyncIterator[str]) -> None:
        try:
            async for delta in source:
                self._on_first()
                await self._queue.put(delta)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - re-raised to the reader
            self.failed = True
            await self._queue.put(_StreamFailure(exc))
            return
        await self._queue.put(_STREAM_END)

    def __aiter__(self) -> DeltaStream:
        return self

    async def __anext__(self) -> str:
        if self._failure is not None:
            raise self._failure
        if self._done:
            raise StopAsyncIteration
        item = await self._queue.get()
        if item is _STREAM_END:
            self._done = True
            raise StopAsyncIteration
        if isinstance(item, _StreamFailure):
            # Kept, so a later reader sees the same failure as the first one.
            self._failure = item.error
            raise item.error
        return str(item)

    async def aclose(self) -> None:
        self._done = True
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


class EarlyReply:
    """One held reply: ``take`` it for the matching request, or ``aclose`` it."""

    def __init__(
        self,
        prepare: Callable[
            [asyncio.Event, datetime], Awaitable[PreparedConversation | None]
        ],
        stream: Callable[[PreparedConversation], DeltaStream],
    ) -> None:
        """``prepare`` gets the event its tools must wait for; None: no reply."""
        # Told to the model in both requests, or a new minute would tell them apart.
        self.asked_at = datetime.now(timezone.utc)
        self._prepare = prepare
        self._open = stream
        self._tools_allowed = asyncio.Event()
        self._prepared: PreparedConversation | None = None
        self._stream: DeltaStream | None = None
        self._task = asyncio.create_task(self._start())

    async def _start(self) -> None:
        prepared = await self._prepare(self._tools_allowed, self.asked_at)
        if prepared is not None:
            self._stream = self._open(prepared)
            self._prepared = prepared

    async def take(
        self, wanted: PreparedConversation
    ) -> tuple[PreparedConversation, DeltaStream] | None:
        """The held reply if it answers ``wanted``; None (and dropped) otherwise."""
        await asyncio.wait({self._task})
        prepared, stream = self._prepared, self._stream
        if (
            prepared is None
            or stream is None
            or stream.failed
            or not prepared.same_request(wanted)
        ):
            await self.aclose()
            return None
        self._prepared = self._stream = None
        self._tools_allowed.set()
        return prepared, stream

    async def aclose(self) -> None:
        self._task.cancel()
        results = await asyncio.gather(self._task, return_exceptions=True)
        if isinstance(results[0], Exception):
            logger.warning("Early reply failed: %s", type(results[0]).__name__)
        stream, self._stream, self._prepared = self._stream, None, None
        if stream is not None:
            await stream.aclose()
