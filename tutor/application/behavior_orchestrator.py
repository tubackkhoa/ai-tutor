from __future__ import annotations

import re
from dataclasses import dataclass

from tutor.application.vision_orchestrator import (
    MultimodalInputOrchestrator,
    VisualInputPlan,
    VisualIntent,
)
from tutor.contracts.ws_turn import ImageAttachment
from tutor.domain.behavior import (
    BehaviorCapability,
    BehaviorDecision,
    BehaviorMode,
    ScreenExpression,
)
from tutor.domain.language import (
    SupportedLanguage,
    detect_language,
    language_name,
    normalize_language,
)

SAFETY_PATTERNS = (
    re.compile(
        r"\b(?:emergency|danger|unsafe|suicide|self[- ]?harm|"
        r"hurt myself|kill myself|abuse)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:khẩn cấp|nguy hiểm|tự tử|tự hại|bị bạo hành|làm đau bản thân)\b",
        re.IGNORECASE,
    ),
)

SENSITIVE_PATTERNS = (
    re.compile(
        r"\b(?:password|passcode|api key|access token|credit card|"
        r"social security|account number)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:mật khẩu|mã bí mật|thẻ tín dụng|số tài khoản)\b", re.IGNORECASE),
)

MEMORY_DISABLE_PATTERNS = (
    re.compile(
        r"\b(?:do not|don't|dont) (?:remember|save|store)(?: this| that)?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bforget (?:this|that|it)\b", re.IGNORECASE),
    re.compile(r"\b(?:đừng|không) (?:nhớ|lưu)(?: điều này)?\b", re.IGNORECASE),
    re.compile(r"\bquên (?:đi )?(?:điều này|chuyện này)\b", re.IGNORECASE),
)

MEMORY_CONTROL_PATTERNS = (
    re.compile(r"\b(?:remember|memorize|save this)\b", re.IGNORECASE),
    re.compile(r"\b(?:nhớ|ghi nhớ|lưu lại)\b", re.IGNORECASE),
)

LEARNING_PATTERNS = (
    re.compile(
        r"\b(?:teach me|practice|pronounce|pronunciation|homework|"
        r"explain|math|science|stem|english lesson)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:học|bài tập|phát âm|luyện tập|giải thích|toán|khoa học|" r"tiếng anh)\b",
        re.IGNORECASE,
    ),
)

EXTENSION_PATTERNS = (
    re.compile(r"\b(?:elsa|duolingo|elsaspeak|stem project)\b", re.IGNORECASE),
)

EMPATHETIC_PATTERNS = (
    re.compile(r"\b(?:sad|upset|scared|afraid|tired|lonely)\b", re.IGNORECASE),
    re.compile(r"\b(?:buồn|lo lắng|sợ|mệt|cô đơn)\b", re.IGNORECASE),
)

ENCOURAGING_PATTERNS = (
    re.compile(r"\b(?:i did it|i won|hard|difficult|try)\b", re.IGNORECASE),
    re.compile(r"\b(?:con làm được|con thắng|khó quá|cố gắng)\b", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class TurnBehavior:
    decision: BehaviorDecision
    visual_plan: VisualInputPlan


class BehaviorOrchestrator:
    """Arbitrate DORA capabilities into one provider-neutral turn plan."""

    def __init__(
        self,
        multimodal: MultimodalInputOrchestrator,
        *,
        default_language: SupportedLanguage = "en",
    ) -> None:
        self._multimodal = multimodal
        self._default_language = normalize_language(default_language)

    @property
    def multimodal(self) -> MultimodalInputOrchestrator:
        return self._multimodal

    def plan(
        self,
        text: str,
        *,
        attachments: list[ImageAttachment],
        camera_mode: str,
        has_live_context: bool,
        recent_visual_age_ms: int | None = None,
    ) -> TurnBehavior:
        visual_plan = self._multimodal.plan(
            text,
            attachments=attachments,
            camera_mode=camera_mode,
            has_live_context=has_live_context,
            recent_visual_age_ms=recent_visual_age_ms,
        )
        safety = _matches(text, SAFETY_PATTERNS)
        sensitive = _matches(text, SENSITIVE_PATTERNS)
        memory_control = _matches(text, MEMORY_CONTROL_PATTERNS)
        memory_disabled = _matches(text, MEMORY_DISABLE_PATTERNS) or sensitive
        learning = _matches(text, LEARNING_PATTERNS)
        extension = learning or _matches(text, EXTENSION_PATTERNS)
        perception = bool(attachments) or visual_plan.intent.value != "none"
        response_language = detect_language(text, default=self._default_language)

        capabilities = [BehaviorCapability.SAFETY, BehaviorCapability.SESSION]
        if perception:
            capabilities.append(BehaviorCapability.PERCEPTION)
        capabilities.extend([BehaviorCapability.LANGUAGE, BehaviorCapability.MEMORY])
        capabilities.append(BehaviorCapability.EXPRESSION)
        if extension:
            capabilities.append(BehaviorCapability.EXTENSION)

        if safety:
            mode = BehaviorMode.SAFETY
            primary = BehaviorCapability.SAFETY
            expression = ScreenExpression.CAUTIOUS
            reason = "Safety arbitration overrides ordinary conversation."
        elif visual_plan.needs_input or attachments:
            mode = BehaviorMode.PERCEPTION
            primary = BehaviorCapability.PERCEPTION
            expression = _tone_for_text(text, learning=learning)
            reason = "Perception is required to ground the response."
        elif memory_control or memory_disabled:
            mode = BehaviorMode.MEMORY_CONTROL
            primary = BehaviorCapability.MEMORY
            expression = _tone_for_text(text, learning=False)
            reason = "The user is controlling memory behavior."
        elif learning:
            mode = BehaviorMode.LEARNING
            primary = BehaviorCapability.EXTENSION
            expression = ScreenExpression.ENCOURAGING
            reason = "Learning intent activates language and extension synergy."
        else:
            mode = BehaviorMode.CONVERSATION
            primary = BehaviorCapability.LANGUAGE
            expression = _tone_for_text(text, learning=False)
            reason = "General conversation uses language, memory, and expression."

        if safety:
            expression = ScreenExpression.CAUTIOUS
        elif _matches(text, EMPATHETIC_PATTERNS):
            expression = ScreenExpression.EMPATHETIC

        decision = BehaviorDecision(
            mode=mode,
            primary_capability=primary,
            active_capabilities=tuple(capabilities),
            response_language=response_language,
            screen_expression=expression,
            memory_retrieval_allowed=not memory_disabled and not safety,
            memory_storage_allowed=not memory_disabled and not safety,
            extensions_allowed=extension,
            synergy_enabled=sum(
                capability
                in {
                    BehaviorCapability.PERCEPTION,
                    BehaviorCapability.MEMORY,
                    BehaviorCapability.EXTENSION,
                }
                for capability in capabilities
            )
            >= 2,
            guidance=_build_guidance(
                mode=mode,
                safety=safety,
                sensitive=sensitive,
                memory_disabled=memory_disabled,
                learning=learning,
                response_language=response_language,
            ),
            reason=reason,
        )
        return TurnBehavior(decision=decision, visual_plan=visual_plan)


def model_visual_plan(
    orchestrator: BehaviorOrchestrator,
    camera_mode: str,
) -> VisualInputPlan:
    """Fresh-frame plan used when the language model asks to look."""
    return orchestrator.multimodal.request_plan(
        VisualIntent.CURRENT_OBJECT,
        camera_mode=camera_mode,
        reason="DORA muốn nhìn để trả lời chính xác.",
    )


def _matches(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _tone_for_text(text: str, *, learning: bool) -> ScreenExpression:
    if _matches(text, ENCOURAGING_PATTERNS) or learning:
        return ScreenExpression.ENCOURAGING
    if re.search(r"\b(?:hello|hi|hey|xin chào|chào)\b", text, re.IGNORECASE):
        return ScreenExpression.WARM
    return ScreenExpression.WARM


def _build_guidance(
    *,
    mode: BehaviorMode,
    safety: bool,
    sensitive: bool,
    memory_disabled: bool,
    learning: bool,
    response_language: SupportedLanguage,
) -> str:
    instructions = [
        "General Behavior Orchestration plan:",
        f"- Primary behavior: {mode.value}.",
        f"- Respond in natural {language_name(response_language)}.",
        (
            "- The companion supports English and Vietnamese; match the user's "
            "current dominant language and do not translate unnecessarily."
        ),
        "- Preserve the child's conversational continuity and established identity.",
        "- Use one coherent response; do not expose internal routing or module names.",
    ]
    if safety:
        instructions.append(
            "- Prioritize immediate safety, encourage contacting a trusted adult "
            "or local emergency help when there may be danger, and do not "
            "diagnose, shame, or promise secrecy."
        )
    elif learning:
        instructions.append(
            "- Treat this as a learning moment: encourage the child's own attempt, "
            "give one useful hint before the full answer, and keep language age-appropriate."
        )
    if sensitive:
        instructions.append(
            "- Do not repeat, store, or ask for credentials or other sensitive identifiers."
        )
    elif memory_disabled:
        instructions.append(
            "- Do not use or create long-term memory for this turn; acknowledge the boundary briefly."
        )
    else:
        instructions.append(
            "- Use only relevant, permitted memories naturally and never invent memories."
        )
    instructions.append(
        "- Screen expression should match the emotional tone without overstating certainty."
    )
    return "\n".join(instructions)
