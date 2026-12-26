from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from functools import partial

from tutor.application.memory_consolidator import MemoryConsolidator
from tutor.application.memory_manager import MemoryManager
from tutor.contracts.ws_turn import ImageAttachment, TurnConfig
from tutor.domain.expression import FACE_PROMPT
from tutor.domain.messages import build_messages
from tutor.domain.prompts import (
    VISION_RESPONSE_GUIDANCE,
    VISUAL_REQUEST_GUIDANCE,
    tool_use_guidance,
)
from tutor.domain.sharing import MemoryScope, says_secret, says_shareable
from tutor.orchestration.agent import ToolAgent
from tutor.ports.llm import StreamingChatModel
from tutor.ports.vision import StreamingVisionProvider, VisionImage


@dataclass(frozen=True, slots=True)
class PreparedConversation:
    messages: list[dict[str, object]]
    images: tuple[VisionImage, ...]
    model_name: str
    use_tools: bool = False
    language: str = "en"
    # Names of the workflows the agent ran for this reply (filled while streaming).
    tool_trace: list[str] = field(default_factory=list)
    # A reply started before its turn counts runs no tool until this is set.
    tools_allowed: asyncio.Event | None = None

    def same_request(self, other: PreparedConversation) -> bool:
        """Whether the model would be asked exactly the same thing."""
        return (
            self.messages == other.messages
            and self.images == other.images
            and self.model_name == other.model_name
            and self.use_tools == other.use_tools
            and self.language == other.language
        )


class ConversationOrchestrator:
    def __init__(
        self,
        *,
        llm: StreamingChatModel,
        vision: StreamingVisionProvider,
        memory: MemoryManager,
        history_limit: int,
        consolidator: MemoryConsolidator | None = None,
        tool_agent: ToolAgent | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._llm = llm
        self._vision = vision
        self._memory = memory
        self._history_limit = history_limit
        self._consolidator = consolidator
        self._tool_agent = tool_agent
        self._today = today

    @property
    def tools_enabled(self) -> bool:
        return self._tool_agent is not None and self._tool_agent.enabled

    async def prepare(
        self,
        user_text: str,
        config: TurnConfig,
        images: tuple[ImageAttachment, ...],
        *,
        include_live_context: bool,
        behavior_guidance: str | None = None,
        memory_scope: MemoryScope = MemoryScope.ALL,
        history: list[dict[str, str]] | None = None,
        allow_visual_request: bool = False,
        allow_tools: bool = False,
        language: str = "en",
        closing_guidance: str | None = None,
        early_tools_allowed: asyncio.Event | None = None,
        asked_at: datetime | None = None,
    ) -> PreparedConversation:
        """``history`` replaces the browser's when someone else is speaking.

        ``early_tools_allowed`` marks a turn that may not count: no memory is
        marked as used and tools wait for the event. ``asked_at`` is the time
        to tell the model (default: now).
        """
        if history is None:
            history = [
                message.model_dump()
                for message in config.history[-self._history_limit :]
            ]
        messages = build_messages(
            user_text,
            history,
            system_prompt=config.system_prompt,
            history_limit=self._history_limit,
        )

        if config.expressions:
            # Constant text right after the system prompt, so providers can cache it.
            messages.insert(1, {"role": "system", "content": FACE_PROMPT})

        memory_context = await asyncio.to_thread(
            partial(
                self._memory.context_for_prompt,
                user_text,
                scope=memory_scope,
                touch=early_tools_allowed is None,
            )
        )
        now = (asked_at or datetime.now(timezone.utc)).astimezone(self._memory.timezone)
        context_messages: list[dict[str, object]] = [
            {"role": "system", "content": f"Local time now: {now:%A %Y-%m-%d %H:%M}."}
        ]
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
        use_tools = allow_tools and not images and self.tools_enabled
        if use_tools and self._tool_agent is not None:
            context_messages.append(
                {
                    "role": "system",
                    "content": tool_use_guidance(
                        self._today().isoformat(),
                        ", ".join(self._tool_agent.workflow_names),
                    ),
                }
            )
        if memory_context:
            context_messages.append({"role": "system", "content": memory_context})

        # What the camera saw earlier may be about the owner.
        if (
            include_live_context
            and config.live_visual_context
            and memory_scope is MemoryScope.ALL
        ):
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

        if closing_guidance:
            # A decision about the very next message works best right before it.
            context_messages.append({"role": "system", "content": closing_guidance})
        messages[-1:-1] = context_messages
        return PreparedConversation(
            messages=messages,
            images=tuple(
                VisionImage(data=image.data, mime_type=image.mime_type)
                for image in images
            ),
            model_name=self._vision.name if images else self._llm.name,
            use_tools=use_tools,
            language=language,
            tools_allowed=early_tools_allowed,
        )

    def stream(self, prepared: PreparedConversation) -> AsyncIterator[str]:
        if prepared.images:
            return self._vision.stream(prepared.messages, prepared.images)
        if prepared.use_tools and self._tool_agent is not None:
            return self._tool_agent.stream(
                prepared.messages,
                language=prepared.language,
                trace=prepared.tool_trace,
                tools_allowed=prepared.tools_allowed,
            )
        return self._llm.stream(prepared.messages)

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
        if says_secret(user_text) or says_shareable(user_text):
            await asyncio.to_thread(
                self._memory.set_recent_share,
                "private" if says_secret(user_text) else "open",
            )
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
