from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import partial

from tutor.application.memory_consolidator import MemoryConsolidator
from tutor.application.memory_manager import MemoryManager
from tutor.contracts.ws_turn import ImageAttachment, TurnConfig
from tutor.domain.messages import build_messages
from tutor.domain.prompts import (
    VISION_RESPONSE_GUIDANCE,
    VISUAL_REQUEST_GUIDANCE,
)
from tutor.ports.llm import StreamingChatModel
from tutor.ports.vision import StreamingVisionProvider, VisionImage


@dataclass(frozen=True, slots=True)
class PreparedConversation:
    messages: list[dict[str, object]]
    images: tuple[VisionImage, ...]
    model_name: str


class ConversationOrchestrator:
    def __init__(
        self,
        *,
        llm: StreamingChatModel,
        vision: StreamingVisionProvider,
        memory: MemoryManager,
        history_limit: int,
        consolidator: MemoryConsolidator | None = None,
    ) -> None:
        self._llm = llm
        self._vision = vision
        self._memory = memory
        self._history_limit = history_limit
        self._consolidator = consolidator

    async def prepare(
        self,
        user_text: str,
        config: TurnConfig,
        images: tuple[ImageAttachment, ...],
        *,
        include_live_context: bool,
        behavior_guidance: str | None = None,
        allow_memory: bool = True,
        allow_visual_request: bool = False,
    ) -> PreparedConversation:
        history = [
            message.model_dump() for message in config.history[-self._history_limit :]
        ]
        messages = build_messages(
            user_text,
            history,
            system_prompt=config.system_prompt,
            history_limit=self._history_limit,
        )

        memory_context = (
            await asyncio.to_thread(
                self._memory.context_for_prompt,
                user_text,
            )
            if allow_memory
            else ""
        )
        context_messages: list[dict[str, object]] = []
        if behavior_guidance:
            context_messages.append({"role": "system", "content": behavior_guidance})
        if images:
            context_messages.append(
                {"role": "system", "content": VISION_RESPONSE_GUIDANCE}
            )
        elif allow_visual_request:
            context_messages.append(
                {"role": "system", "content": VISUAL_REQUEST_GUIDANCE}
            )
        if memory_context:
            context_messages.append({"role": "system", "content": memory_context})

        if include_live_context and config.live_visual_context:
            context_messages.append(
                {
                    "role": "system",
                    "content": (
                        "Latest selected live-camera observation. Treat it as "
                        "temporary context, not as persistent memory: "
                        f"{config.live_visual_context}"
                    ),
                }
            )

        messages[-1:-1] = context_messages
        return PreparedConversation(
            messages=messages,
            images=tuple(
                VisionImage(data=image.data, mime_type=image.mime_type)
                for image in images
            ),
            model_name=self._vision.name if images else self._llm.name,
        )

    def stream(self, prepared: PreparedConversation) -> AsyncIterator[str]:
        return (
            self._vision.stream(prepared.messages, prepared.images)
            if prepared.images
            else self._llm.stream(prepared.messages)
        )

    async def record_turn(
        self,
        user_text: str,
        reply: str | None = None,
        *,
        allow_memory: bool = True,
        share_reply: bool = True,
    ) -> None:
        """Store memories from a completed turn.

        Explicit rule-based memories ("remember that ...") are stored before the
        turn finishes so the very next turn can use them. Model-based retain
        runs afterwards in the background. Replies grounded in camera images are
        never shared with retain, so no visual detail reaches long-term memory.
        """
        if not allow_memory:
            return
        model_retain = self._consolidator is not None and self._consolidator.enabled
        await asyncio.to_thread(
            partial(self._memory.extract_and_store, explicit_only=model_retain),
            user_text,
        )
        if self._consolidator is not None:
            self._consolidator.schedule_retain(
                user_text,
                reply if share_reply else None,
            )
