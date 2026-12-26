import pytest

from tutor.domain.recognition import asks_who_they_are


@pytest.mark.parametrize(
    "text",
    [
        "Bạn có nhận ra mình không",
        "Mình là ai?",
        "nhận ra khuôn mặt mình không",
        "Bạn có nhớ giọng mình không",
        "Mình là chủ nhân của bạn đúng không",
        "Mình tên gì?",
        "Do you recognize my voice?",
        "Who am I?",
    ],
)
def test_asks_who_they_are(text: str) -> None:
    assert asks_who_they_are(text)


@pytest.mark.parametrize(
    "text",
    [
        "Bạn là ai",
        "Con gấu của mình tên gì ấy nhỉ",
        "Chủ nhân của bạn thích gì",
        "Con mèo có nhận ra chủ không",
        "Mình biết mặt trời mọc hướng đông",
        "Bạn nhớ mình kể gì hôm qua không",
        "Ai là tổng thống Mỹ",
    ],
)
def test_other_questions(text: str) -> None:
    assert not asks_who_they_are(text)
