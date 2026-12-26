import pytest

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
        recent_visual_age_ms=10_000,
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


# Phrases a child says while showing DORA something: the rules request a
# fresh frame immediately, without waiting for the language model.
SHOWING_PHRASES = [
    "What am I holding?",
    "Guess what I'm holding",
    "Look at my drawing!",
    "Do you like my drawing?",
    "How do I look today?",
    "Check my homework please",
    "What animal is this",
    "What does this sign say",
    "Read this page to me",
    "what's on my table",
    "Can you help me with this math problem on my paper",
    "Xem bức tranh mình vẽ nè",
    "Mình đang cầm cái gì?",
    "Đố bạn đây là con gì",
    "Đọc giúp mình trang này với",
    "nhìn nè",
    "Bài toán này làm thế nào, mình đưa bạn xem",
]

# General knowledge and chat: never a photo, even though some share words
# with visual questions ("color", "how many", "left", "this", "compare").
NON_VISUAL_PHRASES = [
    "What color is the sky?",
    "What colour are bananas?",
    "How many planets are there?",
    "Can you see the moon in the daytime?",
    "What is that song about the alphabet?",
    "What is this word in Vietnamese: apple?",
    "Compare cats and dogs",
    "Bầu trời màu gì?",
    "Có bao nhiêu hành tinh trong hệ mặt trời?",
    "Mình đi bên trái hay bên phải khi qua đường?",
    "Tell me a story about a dragon",
]


@pytest.mark.parametrize("text", SHOWING_PHRASES)
def test_showing_language_requests_a_fresh_frame(text: str) -> None:
    plan = MultimodalInputOrchestrator().plan(
        text, attachments=[], camera_mode="ready", has_live_context=False
    )

    assert plan.needs_input is True
    assert plan.prefer_recent is False


@pytest.mark.parametrize("text", NON_VISUAL_PHRASES)
def test_general_questions_never_request_a_frame(text: str) -> None:
    plan = MultimodalInputOrchestrator().plan(
        text, attachments=[], camera_mode="ready", has_live_context=False
    )

    assert plan.intent is VisualIntent.NONE
    assert plan.needs_input is False


def test_follow_up_cues_need_a_recent_photo() -> None:
    orchestrator = MultimodalInputOrchestrator(visual_context_ttl_seconds=90)

    without_photo = orchestrator.plan(
        "What color is it?", attachments=[], camera_mode="ready", has_live_context=False
    )
    after_photo = orchestrator.plan(
        "What color is it?",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
        recent_visual_age_ms=20_000,
    )
    stale_photo = orchestrator.plan(
        "What color is it?",
        attachments=[],
        camera_mode="ready",
        has_live_context=False,
        recent_visual_age_ms=200_000,
    )

    assert without_photo.needs_input is False
    assert after_photo.intent is VisualIntent.REUSE_CONTEXT
    assert after_photo.needs_input is True
    assert stale_photo.needs_input is False


def test_visual_request_reason_is_user_facing_vietnamese() -> None:
    plan = MultimodalInputOrchestrator().plan(
        "What am I holding?", attachments=[], camera_mode="off", has_live_context=False
    )

    assert "Visual intent" not in plan.reason
    assert "camera" in plan.reason.lower()
