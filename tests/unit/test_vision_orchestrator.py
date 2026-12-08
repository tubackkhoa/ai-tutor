from tutor.application.vision_orchestrator import (
    MultimodalInputOrchestrator,
    VisualIntent,
)
from tutor.contracts.ws_turn import ImageAttachment


def _image() -> ImageAttachment:
    return ImageAttachment(
        id="frame-1",
        data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
        mime_type="image/png",
        captured_at=1,
        source="camera",
    )


def test_ordinary_text_does_not_request_vision() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "How are you today?",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
    )

    assert plan.intent is VisualIntent.NONE
    assert plan.needs_input is False


def test_current_scene_prefers_a_fresh_frame() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "What do you see?",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
    )

    assert plan.intent is VisualIntent.CURRENT_SCENE
    assert plan.needs_input is True
    assert plan.prefer_recent is False


def test_follow_up_reuses_recent_visual_context() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "What color is it?",
        attachments=[],
        camera_mode="ready",
        has_live_context=True,
    )

    assert plan.intent is VisualIntent.REUSE_CONTEXT
    assert plan.prefer_recent is True
    assert plan.max_age_ms == 90_000


def test_clothing_color_question_requests_or_reuses_visual_context() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "What is the color of my shirt?",
        attachments=[],
        camera_mode="ready",
        has_live_context=True,
    )

    assert plan.intent is VisualIntent.REUSE_CONTEXT
    assert plan.needs_input is True
    assert plan.prefer_recent is True


def test_compare_requests_multiple_relevant_images() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "How does this compare to the previous one?",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
    )

    assert plan.intent is VisualIntent.COMPARE_CONTEXT
    assert plan.max_images == 2


def test_attached_image_skips_capture() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "What is this?",
        attachments=[_image()],
        camera_mode="off",
        has_live_context=False,
    )

    assert plan.needs_input is False


def test_vietnamese_photo_capture_requests_vision() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "Hãy chụp ảnh và cho tôi biết bạn thấy gì.",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
    )

    assert plan.intent is VisualIntent.CURRENT_SCENE
    assert plan.needs_input is True


def test_vietnamese_object_question_requests_vision() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "Cái này là gì?",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
    )

    assert plan.intent is VisualIntent.CURRENT_OBJECT
    assert plan.needs_input is True


def test_vietnamese_visual_follow_up_reuses_context() -> None:
    orchestrator = MultimodalInputOrchestrator()
    plan = orchestrator.plan(
        "Cái ở bên phải màu gì?",
        attachments=[],
        camera_mode="ready",
        has_live_context=True,
    )

    assert plan.intent is VisualIntent.REUSE_CONTEXT
    assert plan.prefer_recent is True
