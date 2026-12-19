from tutor.application.behavior_orchestrator import BehaviorOrchestrator
from tutor.application.vision_orchestrator import (
    MultimodalInputOrchestrator,
    VisualIntent,
)
from tutor.domain.behavior import (
    BehaviorCapability,
    BehaviorMode,
    ScreenExpression,
)


def _orchestrator() -> BehaviorOrchestrator:
    return BehaviorOrchestrator(MultimodalInputOrchestrator())


def test_visual_turn_arbitrates_perception_before_language() -> None:
    plan = _orchestrator().plan(
        "What do you see?",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
    )

    assert plan.visual_plan.intent is VisualIntent.CURRENT_SCENE
    assert plan.decision.mode is BehaviorMode.PERCEPTION
    assert plan.decision.primary_capability is BehaviorCapability.PERCEPTION
    assert BehaviorCapability.PERCEPTION in plan.decision.active_capabilities


def test_safety_turn_overrides_memory_and_uses_cautious_expression() -> None:
    plan = _orchestrator().plan(
        "I feel unsafe and there is an emergency.",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.decision.mode is BehaviorMode.SAFETY
    assert plan.decision.screen_expression is ScreenExpression.CAUTIOUS
    assert plan.decision.memory_retrieval_allowed is False
    assert plan.decision.memory_storage_allowed is False
    assert "trusted adult" in plan.decision.guidance


def test_memory_control_turn_disables_retrieval_and_storage() -> None:
    plan = _orchestrator().plan(
        "Please do not remember this.",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.decision.mode is BehaviorMode.MEMORY_CONTROL
    assert plan.decision.memory_retrieval_allowed is False
    assert plan.decision.memory_storage_allowed is False


def test_learning_turn_activates_extension_synergy() -> None:
    plan = _orchestrator().plan(
        "Can you teach me how to pronounce this English word?",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.decision.mode is BehaviorMode.LEARNING
    assert plan.decision.primary_capability is BehaviorCapability.EXTENSION
    assert plan.decision.extensions_allowed is True
    assert plan.decision.screen_expression is ScreenExpression.ENCOURAGING
    assert plan.decision.synergy_enabled is True


def test_vietnamese_input_selects_vietnamese_response_language() -> None:
    plan = _orchestrator().plan(
        "Con muốn học cách phát âm từ này.",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.decision.response_language == "vi"
    assert "Respond in natural Vietnamese" in plan.decision.guidance


def test_english_input_selects_english_response_language() -> None:
    plan = _orchestrator().plan(
        "Can we build a paper rocket together?",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.decision.response_language == "en"
    assert "Respond in natural English" in plan.decision.guidance


def test_short_ambiguous_turn_keeps_previous_user_language() -> None:
    plan = _orchestrator().plan(
        "ok",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
        previous_user_text="Mình vừa đi đá bóng về",
    )

    assert plan.decision.response_language == "vi"
    assert "Respond in natural Vietnamese" in plan.decision.guidance


def test_learning_question_is_answered_directly() -> None:
    plan = _orchestrator().plan(
        "Phi tiêu tiếng Anh là gì?",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.decision.mode is BehaviorMode.LEARNING
    assert "answer it directly" in plan.decision.guidance
    assert "hint before the full answer" not in plan.decision.guidance


def test_practice_request_encourages_own_attempt() -> None:
    plan = _orchestrator().plan(
        "Can you help me practice my homework?",
        attachments=[],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.decision.mode is BehaviorMode.LEARNING
    assert "hint before the full answer" in plan.decision.guidance
