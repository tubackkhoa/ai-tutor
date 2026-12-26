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


# Rules are the precise fast path: they request a frame immediately only for
# unmistakable "look now" language. Ambiguous questions are left to the
# language model, which may ask to look by replying with LOOK_MARKER.
_I = re.IGNORECASE
_SHOWABLE = (
    r"(?:drawing|picture|painting|homework|handwriting|worksheet|writing|work|"
    r"answer|answers|outfit|shirt|dress|hat|hair|toy|lego|building|card|"
    r"tranh|bức tranh|hình|ảnh|bài|chữ|áo|váy|đồ chơi)"
)

CURRENT_SCENE_PATTERNS = (
    re.compile(r"\bwhat (?:do|can) you see\b", _I),
    re.compile(r"\bdescribe (?:the|this|my) (?:scene|room|view|picture|drawing)\b", _I),
    re.compile(r"\blook (?:at (?:this|that|me|my|these|it)|around|here)\b", _I),
    re.compile(r"\bcan you see (?:me|this|that|it|my|what)\b", _I),
    re.compile(r"\bhow do i look\b", _I),
    re.compile(r"\bwhat(?:'s| is) on my \w+", _I),
    re.compile(r"\b(?:take|snap|capture) (?:a |an )?(?:photo|picture|image)\b", _I),
    re.compile(r"\b(?:use|open) the camera\b", _I),
    re.compile(r"\b(?:bạn )?(?:có )?(?:nhìn |trông )?thấy gì\b", _I),
    re.compile(r"\b(?:hãy |giúp tôi )?chụp (?:một )?(?:tấm )?(?:ảnh|hình)\b", _I),
    re.compile(r"\b(?:nhìn|quan sát) (?:xem|giúp|cái này|thử|nè|này|đi)\b", _I),
    re.compile(r"\b(?:đưa|cho) (?:bạn|dora|cậu) xem\b", _I),
    re.compile(rf"\bxem (?:giúp |hộ )?(?:mình |tôi |em )?(?:{_SHOWABLE})\b", _I),
)

CURRENT_OBJECT_PATTERNS = (
    # "what is this?" but not "what is this word in Vietnamese" / "that song"
    re.compile(
        r"\bwhat(?:'s| is) (?:this|that)\b(?!\s+(?:word|song|sound|called|mean|"
        r"means|in\b|about|for\b|like\b|thing you said))",
        _I,
    ),
    re.compile(
        r"\bwhat (?:animal|thing|object|toy|bug|insect|plant|flower|bird|fruit|"
        r"shape|letter|number|kind of \w+) is (?:this|that)\b",
        _I,
    ),
    re.compile(r"\bidentify (?:this|that|the object)\b", _I),
    re.compile(r"\bwhat(?:'s| is) in (?:my|the) hand\b", _I),
    re.compile(
        r"\b(?:what am i|guess what i(?:'m| am)) "
        r"(?:holding|wearing|showing|pointing at|carrying)\b",
        _I,
    ),
    re.compile(r"\bwhat do i have (?:in my hand|here)\b", _I),
    re.compile(
        rf"\b(?:do you like|how is|how's|is|check|rate|look at) (?:my|this) "
        rf"{_SHOWABLE}s?\b",
        _I,
    ),
    re.compile(r"\b(?:cái|vật|đồ vật) này là gì\b", _I),
    re.compile(r"\bđây là (?:(?:cái|con|vật|chữ|số|hình) )?gì\b", _I),
    re.compile(r"\bnhận diện (?:giúp )?(?:vật|đồ vật|cái này)\b", _I),
    re.compile(r"\b(?:mình|tôi|em) (?:đang )?cầm (?:cái |con )?gì\b", _I),
    re.compile(r"\btrong tay (?:mình|tôi|em) (?:có )?(?:cái )?gì\b", _I),
    re.compile(rf"\b{_SHOWABLE} (?:của )?(?:mình|tôi|em) (?:đẹp|đúng|sao|thế nào)", _I),
)

READ_PATTERNS = (
    re.compile(r"\bcan you read (?:this|that|it|my)\b", _I),
    re.compile(r"\bwhat does (?:it|(?:this|that|the|my)(?: \w+)?) say\b", _I),
    re.compile(
        r"\bread (?:this|that|my) (?:page|sign|word|words|book|label|card|"
        r"letter|note|paragraph|sentence|story)\b",
        _I,
    ),
    re.compile(r"\bextract (?:the )?text\b", _I),
    re.compile(
        r"\b(?:this|that) (?:math |maths )?(?:problem|question|exercise|sum)\b"
        r".*\b(?:paper|page|worksheet|book|notebook)\b",
        _I,
    ),
    re.compile(
        r"\bđọc (?:giúp |hộ )?(?:mình |tôi |em )?(?:dòng chữ|chữ|nội dung|trang|"
        r"bài|câu|tờ|biển)\b.*\b(?:này|kia|đó|nè)\b",
        _I,
    ),
    re.compile(r"\b(?:trong|trên) (?:ảnh|hình|giấy|biển) (?:có )?ghi gì\b", _I),
)

# Follow-ups only mean "look again" right after a photo; on their own they
# are general knowledge ("what color is the sky?", "how many planets?").
COMPARE_PATTERNS = (
    re.compile(r"\bcompare (?:this|that|it|them)\b", _I),
    re.compile(r"\bprevious (?:one|image|picture|photo)\b", _I),
    re.compile(r"\bbefore (?:and|vs|versus)\b", _I),
    re.compile(r"\bso sánh (?:với )?(?:cái|ảnh|hình) (?:trước|này)\b", _I),
    re.compile(r"\b(?:cái|ảnh|hình) trước\b", _I),
)

REUSE_PATTERNS = (
    re.compile(r"\bwhat colou?r (?:is|are)\b", _I),
    re.compile(r"\bwhat (?:is|'s) the colou?r of\b", _I),
    re.compile(r"\bcolou?r of (?:my|the|this|that)\b", _I),
    re.compile(
        r"\b(?:shirt|t-shirt|top|jacket|dress|pants|hat|glasses)\b"
        r".*\bcolou?r\b|\bcolou?r\b.*\b(?:shirt|t-shirt|top|jacket|dress|pants|hat|glasses)\b",
        _I,
    ),
    re.compile(r"\bmàu (?:áo|quần|váy|mũ|kính)\b.*\b(?:gì|nào)\b", _I),
    re.compile(r"\b(?:on|in) the (?:left|right|middle|back|front)\b", _I),
    re.compile(r"\bhow many (?:are there|objects|of them)\b", _I),
    re.compile(r"\bwhat about (?:that|this|it|the one)\b", _I),
    re.compile(r"\b(?:this|that) (?:object|thing|item|picture|image)\b", _I),
    re.compile(r"\bmàu gì\b", _I),
    re.compile(r"\bbên (?:trái|phải|giữa)\b", _I),
    re.compile(r"\bcó bao nhiêu\b", _I),
)

FRESH_FRAME_MAX_AGE_MS = 8_000

_INTENT_REASONS = {
    VisualIntent.CURRENT_SCENE: "DORA cần nhìn khung cảnh trước camera để trả lời.",
    VisualIntent.CURRENT_OBJECT: "DORA cần nhìn thứ bạn đang cho xem để trả lời.",
    VisualIntent.READ_TEXT: "DORA cần nhìn rõ chữ để đọc giúp bạn.",
    VisualIntent.REUSE_CONTEXT: "DORA cần xem lại hình vừa chụp.",
    VisualIntent.COMPARE_CONTEXT: "DORA cần các hình gần đây để so sánh.",
}


class MultimodalInputOrchestrator:
    def __init__(self, *, visual_context_ttl_seconds: int = 90) -> None:
        self._ttl_ms = max(1, visual_context_ttl_seconds) * 1000

    def classify(
        self,
        text: str,
        *,
        has_recent_visual: bool = False,
    ) -> VisualIntent:
        if has_recent_visual and _matches(text, COMPARE_PATTERNS):
            return VisualIntent.COMPARE_CONTEXT
        if _matches(text, READ_PATTERNS):
            return VisualIntent.READ_TEXT
        if _matches(text, CURRENT_SCENE_PATTERNS):
            return VisualIntent.CURRENT_SCENE
        if _matches(text, CURRENT_OBJECT_PATTERNS):
            return VisualIntent.CURRENT_OBJECT
        if has_recent_visual and _matches(text, REUSE_PATTERNS):
            return VisualIntent.REUSE_CONTEXT
        return VisualIntent.NONE

    def plan(
        self,
        text: str,
        *,
        attachments: list[ImageAttachment],
        camera_mode: str,
        has_live_context: bool,
        recent_visual_age_ms: int | None = None,
    ) -> VisualInputPlan:
        if attachments:
            return VisualInputPlan(
                intent=VisualIntent.CURRENT_OBJECT,
                needs_input=False,
                prefer_recent=False,
                max_age_ms=self._ttl_ms,
                max_images=min(4, len(attachments)),
                reason="Bạn đã gửi kèm hình ảnh.",
            )

        has_recent_visual = (
            has_live_context
            or camera_mode == "live"
            or (
                recent_visual_age_ms is not None
                and recent_visual_age_ms <= self._ttl_ms
            )
        )
        intent = self.classify(text, has_recent_visual=has_recent_visual)
        if intent is VisualIntent.NONE:
            return VisualInputPlan(
                intent=intent,
                needs_input=False,
                prefer_recent=False,
                max_age_ms=self._ttl_ms,
                max_images=0,
                reason="No visual intent detected.",
            )

        follow_up = intent in {
            VisualIntent.REUSE_CONTEXT,
            VisualIntent.COMPARE_CONTEXT,
        }
        return self.request_plan(
            intent,
            camera_mode=camera_mode,
            prefer_recent=follow_up,
            max_images=2 if intent is VisualIntent.COMPARE_CONTEXT else 1,
        )

    def request_plan(
        self,
        intent: VisualIntent,
        *,
        camera_mode: str,
        prefer_recent: bool = False,
        max_images: int = 1,
        reason: str | None = None,
    ) -> VisualInputPlan:
        """Plan a frame request; fresh frames unless a follow-up may reuse one."""
        camera_note = (
            " Camera đang bật, DORA sẽ tự chụp một khung hình."
            if camera_mode in {"ready", "live"}
            else " Hãy bật Camera Ready hoặc tải một ảnh lên."
        )
        return VisualInputPlan(
            intent=intent,
            needs_input=True,
            prefer_recent=prefer_recent,
            max_age_ms=self._ttl_ms if prefer_recent else FRESH_FRAME_MAX_AGE_MS,
            max_images=max_images,
            reason=(reason or _INTENT_REASONS[intent]) + camera_note,
        )


def _matches(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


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
