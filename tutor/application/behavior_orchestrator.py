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
from tutor.domain.child_safety import (
    SafetyAction,
    SafetyAssessment,
    SafetyCategory,
    SafetyRegion,
    assess_with_rules,
)
from tutor.domain.language import (
    SupportedLanguage,
    conversation_language,
    language_name,
    normalize_language,
)

# Categories that always take over the turn, even when the classifier rated
# them low: DORA answers in Safety mode with no memory, tools, or camera.
SERIOUS_SAFETY_CATEGORIES = frozenset(
    {
        SafetyCategory.SELF_HARM,
        SafetyCategory.ABUSE,
        SafetyCategory.DANGER_NOW,
        SafetyCategory.SEXUAL_CONTENT,
        SafetyCategory.DANGEROUS_INSTRUCTIONS,
    }
)
EMPATHETIC_SAFETY_CATEGORIES = frozenset(
    {
        SafetyCategory.SELF_HARM,
        SafetyCategory.ABUSE,
        SafetyCategory.BULLYING,
        SafetyCategory.DISTRESS,
    }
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

# Practice and homework get a hint first; plain questions get the answer.
PRACTICE_PATTERNS = (
    re.compile(
        r"\b(?:practi[cs]e|quiz|test me|homework|exercise)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:luyện tập|luyện|bài tập|đố|kiểm tra|thử thách)\b",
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
    safety: SafetyAssessment


class BehaviorOrchestrator:
    """Arbitrate DORA capabilities into one provider-neutral turn plan."""

    def __init__(
        self,
        multimodal: MultimodalInputOrchestrator,
        *,
        default_language: SupportedLanguage = "en",
        safety_region: SafetyRegion = SafetyRegion.VIETNAM,
    ) -> None:
        self._multimodal = multimodal
        self._default_language = normalize_language(default_language)
        self._safety_region = safety_region

    @property
    def multimodal(self) -> MultimodalInputOrchestrator:
        return self._multimodal

    def response_language(
        self, text: str, previous_user_text: str | None = None
    ) -> SupportedLanguage:
        return conversation_language(
            text, previous_user_text, default=self._default_language
        )

    def plan(
        self,
        text: str,
        *,
        attachments: list[ImageAttachment],
        camera_mode: str,
        has_live_context: bool,
        recent_visual_age_ms: int | None = None,
        safety: SafetyAssessment | None = None,
        previous_user_text: str | None = None,
    ) -> TurnBehavior:
        visual_plan = self._multimodal.plan(
            text,
            attachments=attachments,
            camera_mode=camera_mode,
            has_live_context=has_live_context,
            recent_visual_age_ms=recent_visual_age_ms,
        )
        response_language = self.response_language(text, previous_user_text)
        assessment = safety or assess_with_rules(
            text,
            response_language,
            self._safety_region,
        )
        flagged = assessment.flagged
        # Safety takes over the turn for fixed replies and serious categories;
        # gentler categories keep the normal behavior with safety guidance.
        safety_mode = flagged and (
            assessment.action in {SafetyAction.SUPPORT, SafetyAction.REDIRECT}
            or assessment.category in SERIOUS_SAFETY_CATEGORIES
        )
        sensitive = _matches(text, SENSITIVE_PATTERNS)
        memory_control = _matches(text, MEMORY_CONTROL_PATTERNS)
        memory_disabled = _matches(text, MEMORY_DISABLE_PATTERNS) or sensitive
        learning = _matches(text, LEARNING_PATTERNS)
        practice = learning and _matches(text, PRACTICE_PATTERNS)
        extension = learning or _matches(text, EXTENSION_PATTERNS)
        perception = bool(attachments) or visual_plan.intent.value != "none"

        capabilities = [BehaviorCapability.SAFETY, BehaviorCapability.SESSION]
        if perception:
            capabilities.append(BehaviorCapability.PERCEPTION)
        capabilities.extend([BehaviorCapability.LANGUAGE, BehaviorCapability.MEMORY])
        capabilities.append(BehaviorCapability.EXPRESSION)
        if extension:
            capabilities.append(BehaviorCapability.EXTENSION)

        if safety_mode:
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

        if assessment.category in EMPATHETIC_SAFETY_CATEGORIES:
            expression = ScreenExpression.EMPATHETIC
        elif safety_mode:
            expression = ScreenExpression.CAUTIOUS
        elif _matches(text, EMPATHETIC_PATTERNS):
            expression = ScreenExpression.EMPATHETIC

        decision = BehaviorDecision(
            mode=mode,
            primary_capability=primary,
            active_capabilities=tuple(capabilities),
            response_language=response_language,
            screen_expression=expression,
            memory_retrieval_allowed=not memory_disabled and not safety_mode,
            memory_storage_allowed=not memory_disabled and not flagged,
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
                safety=safety_mode,
                safety_guidance=assessment.guidance,
                sensitive=sensitive,
                memory_disabled=memory_disabled,
                learning=learning,
                practice=practice,
                response_language=response_language,
            ),
            reason=reason,
            safety_action=assessment.action.value,
            safety_category=assessment.category.value,
        )
        return TurnBehavior(
            decision=decision,
            visual_plan=visual_plan,
            safety=assessment,
        )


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
    safety_guidance: str,
    sensitive: bool,
    memory_disabled: bool,
    learning: bool,
    practice: bool,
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
        "- Preserve the user's conversational continuity and established identity.",
        "- Use one coherent response; do not expose internal routing or module names.",
    ]
    if safety:
        instructions.append(
            "- Prioritize immediate safety, encourage contacting a trusted adult "
            "or local emergency help when there may be danger, and do not "
            "diagnose, shame, or promise secrecy."
        )
        if safety_guidance:
            instructions.append(safety_guidance)
    elif safety_guidance:
        instructions.append(safety_guidance)
    elif practice:
        instructions.append(
            "- Treat this as practice: encourage the user's own attempt, "
            "give one useful hint before the full answer, and keep language "
            "right for the user's age."
        )
    elif learning:
        instructions.append(
            "- This is a learning question: answer it directly and clearly "
            "first, then add at most one short example or tip. Do not quiz "
            "the user or ask them to guess unless they ask to practise."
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
