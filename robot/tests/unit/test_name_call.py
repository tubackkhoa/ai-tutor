import pytest

from tutor.domain.name_call import detect_name_call


@pytest.mark.parametrize(
    "text",
    [
        "DORA ơi",
        "Đô ra ơi!",
        "đo ra",
        "Này DORA",
        "Dora ơi, Dora ơi",
        "DORA có đây không",
        "Chào DORA",
        "Nora ơi",
        "Ora ơi",
        "Lo gia ơi",
        "Nô na ơi",
        "Đô già ơi",
        "Đâu xa ơi",
    ],
)
def test_only_the_name(text: str) -> None:
    call = detect_name_call(text)
    assert call.called and call.only_name


@pytest.mark.parametrize(
    "text",
    [
        "DORA ơi hôm nay trời thế nào",
        "DORA ơi, mấy giờ rồi?",
        "Kể chuyện đi DORA ơi",
        "DORA kể chuyện đi",
        "Nora ơi mấy giờ rồi",
        "Nó ra ơi mấy giờ rồi",
        "DORA ơi, bật bếp ga lên cho con",
    ],
)
def test_the_name_with_a_request(text: str) -> None:
    call = detect_name_call(text)
    assert call.called and not call.only_name


@pytest.mark.parametrize(
    "text",
    [
        "Đô la Mỹ bao nhiêu",
        "đó ra sao",
        "Mai đỗ ra trường",
        "đỡ ra rồi",
        "Đỗ ra ngoài",
        "đồ ra đây",
        "Con thích DORA",
        "Nó ra ngoài chơi rồi",
        "Bố già ơi",
        "Bố ơi",
        "Lo ra ngoài đi",
        "Hoa ơi",
        "Đâu xa đâu",
        "Bạn DORA hôm qua kể",
        "",
    ],
)
def test_ordinary_speech_is_not_a_call(text: str) -> None:
    assert not detect_name_call(text).called
