from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from tutor.contracts.ws_turn import ImageAttachment
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.vision import StreamingVisionProvider, VisionImage


class VisualIntent(str, Enum):
    NONE = "none"
    CURRENT_SCENE = "current_scene"
    CURRENT_OBJECT = "current_object"
    READ_TEXT = "read_text"
    REUSE_CONTEXT = "reuse_context"
    COMPARE_CONTEXT = "compare_context"


@dataclass(frozen=True, slots=True)
class VisualInputPlan:
    intent: VisualIntent
    needs_input: bool
    prefer_recent: bool
    max_age_ms: int
    max_images: int
    reason: str


@dataclass(frozen=True, slots=True)
class VisualInputResolution:
    images: tuple[ImageAttachment, ...] = ()
    unavailable_reason: str | None = None


CURRENT_SCENE_PATTERNS = (
    re.compile(r"\bwhat (?:do|can) you see\b", re.IGNORECASE),
    re.compile(r"\bdescribe (?:the|this) (?:scene|room|view)\b", re.IGNORECASE),
    re.compile(r"\blook (?:at|around|there)\b", re.IGNORECASE),
    re.compile(r"\bcan you see\b", re.IGNORECASE),
    re.compile(
        r"\b(?:take|snap|capture) (?:a |an )?(?:photo|picture|image)\b", re.IGNORECASE
    ),
    re.compile(r"\b(?:use|open) the camera\b", re.IGNORECASE),
    re.compile(r"\b(?:bạn )?(?:có )?(?:nhìn |trông )?thấy gì\b", re.IGNORECASE),
    re.compile(
        r"\b(?:hãy |giúp tôi )?chụp (?:một )?(?:tấm )?(?:ảnh|hình)\b", re.IGNORECASE
    ),
    re.compile(r"\b(?:nhìn|quan sát) (?:xem|giúp|cái này|thử)\b", re.IGNORECASE),
)

CURRENT_OBJECT_PATTERNS = (
    re.compile(r"\bwhat is (?:this|that)\b", re.IGNORECASE),
    re.compile(r"\bidentify (?:this|that|the object)\b", re.IGNORECASE),
    re.compile(r"\bwhat(?:'s| is) in (?:my|the) hand\b", re.IGNORECASE),
    re.compile(r"\b(?:cái|vật|đồ vật) này là gì\b", re.IGNORECASE),
    re.compile(r"\bđây là (?:cái gì|gì)\b", re.IGNORECASE),
    re.compile(r"\bnhận diện (?:giúp )?(?:vật|đồ vật|cái này)\b", re.IGNORECASE),
)

READ_PATTERNS = (
    re.compile(r"\bcan you read (?:this|that|it)\b", re.IGNORECASE),
    re.compile(r"\bwhat does (?:this|that|it) say\b", re.IGNORECASE),
    re.compile(r"\bextract (?:the )?text\b", re.IGNORECASE),
    re.compile(r"\bđọc (?:giúp |hộ )?(?:dòng chữ|chữ|nội dung) này\b", re.IGNORECASE),
    re.compile(r"\b(?:trong|trên) (?:ảnh|hình) (?:có )?ghi gì\b", re.IGNORECASE),
)

COMPARE_PATTERNS = (
    re.compile(r"\bcompare\b", re.IGNORECASE),
    re.compile(r"\bprevious (?:one|image|picture)\b", re.IGNORECASE),
    re.compile(r"\bbefore (?:and|vs|versus)\b", re.IGNORECASE),
    re.compile(r"\bdifference between\b", re.IGNORECASE),
    re.compile(r"\bso sánh\b", re.IGNORECASE),
    re.compile(r"\b(?:cái|ảnh|hình) trước\b", re.IGNORECASE),
)

REUSE_PATTERNS = (
    re.compile(r"\bwhat colou?r (?:is|are)\b", re.IGNORECASE),
    re.compile(r"\bwhat (?:is|'s) the colou?r of\b", re.IGNORECASE),
    re.compile(r"\bcolou?r of (?:my|the|this|that)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:shirt|t-shirt|top|jacket|dress|pants|hat|glasses)\b"
        r".*\bcolou?r\b|\bcolou?r\b.*\b(?:shirt|t-shirt|top|jacket|dress|pants|hat|glasses)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmàu (?:áo|quần|váy|mũ|kính)\b.*\b(?:gì|nào)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bon the (?:left|right|middle)\b", re.IGNORECASE),
    re.compile(r"\bhow many (?:are there|objects)\b", re.IGNORECASE),
    re.compile(r"\bwhat about (?:that|this|it)\b", re.IGNORECASE),
    re.compile(r"\b(?:this|that) (?:object|thing|item|picture|image)\b", re.IGNORECASE),
    re.compile(r"\bmàu gì\b", re.IGNORECASE),
    re.compile(r"\bbên (?:trái|phải|giữa)\b", re.IGNORECASE),
    re.compile(r"\bcó bao nhiêu\b", re.IGNORECASE),
)


class MultimodalInputOrchestrator:
    def __init__(self, *, visual_context_ttl_seconds: int = 90) -> None:
        self._ttl_ms = max(1, visual_context_ttl_seconds) * 1000

    def classify(self, text: str) -> VisualIntent:
        if any(pattern.search(text) for pattern in COMPARE_PATTERNS):
            return VisualIntent.COMPARE_CONTEXT
        if any(pattern.search(text) for pattern in READ_PATTERNS):
            return VisualIntent.READ_TEXT
        if any(pattern.search(text) for pattern in CURRENT_SCENE_PATTERNS):
            return VisualIntent.CURRENT_SCENE
        if any(pattern.search(text) for pattern in CURRENT_OBJECT_PATTERNS):
            return VisualIntent.CURRENT_OBJECT
        if any(pattern.search(text) for pattern in REUSE_PATTERNS):
            return VisualIntent.REUSE_CONTEXT
        return VisualIntent.NONE

    def plan(
        self,
        text: str,
        *,
        attachments: list[ImageAttachment],
        camera_mode: str,
        has_live_context: bool,
    ) -> VisualInputPlan:
        if attachments:
            return VisualInputPlan(
                intent=VisualIntent.CURRENT_OBJECT,
                needs_input=False,
                prefer_recent=False,
                max_age_ms=self._ttl_ms,
                max_images=min(4, len(attachments)),
                reason="User provided an image attachment.",
            )

        intent = self.classify(text)
        if intent is VisualIntent.NONE:
            return VisualInputPlan(
                intent=intent,
                needs_input=False,
                prefer_recent=False,
                max_age_ms=self._ttl_ms,
                max_images=0,
                reason="No visual intent detected.",
            )

        prefer_recent = intent is not VisualIntent.CURRENT_SCENE
        max_images = 2 if intent is VisualIntent.COMPARE_CONTEXT else 1
        max_age_ms = self._ttl_ms if prefer_recent else 8_000
        camera_note = (
            " Camera Ready can supply a fresh local frame."
            if camera_mode in {"ready", "live"}
            else " Camera is off; enable it or upload an image."
        )
        live_note = (
            " A live observation exists but a still image is required for "
            "reliable visual reasoning."
            if has_live_context
            else ""
        )
        return VisualInputPlan(
            intent=intent,
            needs_input=True,
            prefer_recent=prefer_recent,
            max_age_ms=max_age_ms,
            max_images=max_images,
            reason=f"Visual intent detected: {intent.value}.{camera_note}{live_note}",
        )


class VisionManager:
    def __init__(
        self,
        provider: StreamingVisionProvider,
        orchestrator: MultimodalInputOrchestrator,
    ) -> None:
        self._provider = provider
        self._orchestrator = orchestrator

    @property
    def input_orchestrator(self) -> MultimodalInputOrchestrator:
        return self._orchestrator

    @property
    def model_name(self) -> str:
        return self._provider.name

    async def is_available(self) -> bool:
        return await self._provider.is_available()

    async def observe_live(
        self,
        *,
        image: ImageAttachment,
        question: str,
        prior_context: str | None,
    ) -> str:
        messages: list[dict[str, object]] = [
            {
                "role": "system",
                "content": (
                    "You are observing selected live camera frames for a "
                    "friendly local companion. Be accurate and concise. Do not "
                    "invent details that are not visible."
                ),
            }
        ]
        if prior_context:
            messages.append(
                {
                    "role": "system",
                    "content": f"Previous live observation: {prior_context}",
                }
            )
        messages.append({"role": "user", "content": question})
        parts: list[str] = []
        async for delta in self._provider.stream(
            messages,
            [VisionImage(data=image.data, mime_type=image.mime_type)],
        ):
            parts.append(delta)
        summary = "".join(parts).strip()
        if not summary:
            raise ProviderUnavailableError(
                "The vision model returned an empty observation."
            )
        return summary


def resolve_visual_images(
    plan: VisualInputPlan,
    resolution: VisualInputResolution,
) -> tuple[ImageAttachment, ...]:
    if resolution.unavailable_reason:
        return ()
    return resolution.images[: plan.max_images]
