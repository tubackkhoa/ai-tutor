from __future__ import annotations

import asyncio
from dataclasses import dataclass

from tutor.application.memory_manager import MemoryManager
from tutor.contracts.ws_turn import ImageAttachment, TurnConfig
from tutor.domain.messages import build_messages
from tutor.domain.prompts import VISION_RESPONSE_GUIDANCE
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
    ) -> None:
        self._llm = llm
        self._vision = vision
        self._memory = memory
        self._history_limit = history_limit

    async def prepare(
        self,
        user_text: str,
        config: TurnConfig,
        images: tuple[ImageAttachment, ...],
        *,
        include_live_context: bool,
        behavior_guidance: str | None = None,
        allow_memory: bool = True,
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

    async def stream(self, prepared: PreparedConversation):
        stream = (
            self._vision.stream(prepared.messages, prepared.images)
            if prepared.images
            else self._llm.stream(prepared.messages)
        )
        async for delta in stream:
            yield delta

    async def record_turn(self, user_text: str, *, allow_memory: bool = True) -> None:
        if not allow_memory:
            return
        await asyncio.to_thread(
            self._memory.extract_and_store,
            user_text,
        )
