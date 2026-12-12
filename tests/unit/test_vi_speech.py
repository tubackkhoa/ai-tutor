import pytest

from tutor.application.text_stream import SentenceTTSSplitter
from tutor.domain.speech_text import clean_for_tts
from tutor.domain.vi_speech import (
    normalize_vietnamese_speech,
    number_words,
    spoken_digits_to_numbers,
)


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (0, "không"),
        (5, "năm"),
        (10, "mười"),
        (11, "mười một"),
        (15, "mười lăm"),
        (21, "hai mươi mốt"),
        (24, "hai mươi tư"),
        (25, "hai mươi lăm"),
        (105, "một trăm linh năm"),
        (2_005, "hai nghìn không trăm linh năm"),
        (10_000, "mười nghìn"),
        (1_050_000, "một triệu không trăm năm mươi nghìn"),
        (4_950_000, "bốn triệu chín trăm năm mươi nghìn"),
        (128_400_000, "một trăm hai mươi tám triệu bốn trăm nghìn"),
        (2_000_000_000, "hai tỷ"),
    ],
)
def test_number_words_follow_vietnamese_reading(value: int, words: str) -> None:
    assert number_words(value) == words


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("giá 10.000 đồng", "giá mười nghìn đồng"),
        ("Số dư 4.950.000 đ.", "Số dư bốn triệu chín trăm năm mươi nghìn đồng."),
        ("nạp 50k", "nạp năm mươi nghìn đồng"),
        (
            "bán 128.400.000 đ/lượng",
            "bán một trăm hai mươi tám triệu bốn trăm nghìn đồng một lượng",
        ),
        ("ST10K gửi 191", "ét tê mười ca gửi một chín một"),
        ("bấm *098#", "bấm sao không chín tám thăng"),
        ("số 0928686968", "số không chín hai tám, sáu tám sáu, chín sáu tám"),
        ("số đuôi 567", "số đuôi năm sáu bảy"),
        ("lúc 14:20", "lúc mười bốn giờ hai mươi phút"),
        (
            "00:00 ngày 06/12/2026",
            "không giờ ngày sáu tháng mười hai năm hai nghìn không trăm hai mươi sáu",
        ),
        (
            "hạn 01/12/2026",
            "hạn ngày một tháng mười hai năm hai nghìn không trăm hai mươi sáu",
        ),
        ("được 2GB", "được hai gi ga bai"),
        ("6GB/ngày", "sáu gi ga bai một ngày"),
        ("máy 4G", "máy bốn gờ"),
        ("gói 5G150", "gói năm gờ một trăm năm mươi"),
        ("3.932 USD/oz", "ba nghìn chín trăm ba mươi hai đô la một ao xơ"),
        ("lãi 4,5%", "lãi bốn phẩy năm phần trăm"),
        ("dùng 1.0/1.0GB", "dùng một trên một gi ga bai"),
        ("soạn S-T-10-K", "soạn ét, tê, mười, ca"),
        ("HUY ST10K", "huỷ ét tê mười ca"),
        ("gọi 1800 8098", "gọi một tám không không tám không chín tám"),
        ("hết data lúc 14:20", "hết đa ta lúc mười bốn giờ hai mươi phút"),
    ],
)
def test_vietnamese_speech_normalizer(text: str, spoken: str) -> None:
    assert normalize_vietnamese_speech(text) == spoken


def test_normalized_speech_survives_tts_cleaning() -> None:
    spoken = clean_for_tts(
        normalize_vietnamese_speech("Bấm *098# hoặc gửi 191, giá 10.000 đ/ngày.")
    )
    assert (
        spoken
        == "Bấm sao không chín tám thăng hoặc gửi một chín một, giá mười nghìn đồng một ngày."
    )
    assert not any(char.isdigit() for char in spoken)


def test_splitter_keeps_thousands_and_decimals_in_one_sentence() -> None:
    splitter = SentenceTTSSplitter()
    sentences: list[str] = []
    for char in "Ví còn 4.950.000 đồng ạ. Pi là 3.14 nhé bạn.":
        sentences += splitter.feed(char)
    sentences += splitter.flush()
    assert sentences == ["Ví còn 4.950.000 đồng ạ.", "Pi là 3.14 nhé bạn."]


def test_splitter_normalizes_before_symbols_are_stripped() -> None:
    splitter = SentenceTTSSplitter(normalize_vietnamese_speech)
    sentences = splitter.feed("Anh bấm *098# hoặc soạn ST10K gửi 191 ạ.\n")
    assert sentences == [
        "Anh bấm sao không chín tám thăng hoặc soạn ét tê mười ca gửi một chín một ạ."
    ]


@pytest.mark.parametrize(
    ("text", "converted"),
    [
        ("bốn năm sáu bảy", "4567"),
        ("là một hai một năm ạ", "là 1215 ạ"),
        (
            "sửa thành không chín không một, hai ba bốn, chín chín chín sáu giúp anh",
            "sửa thành 09012349996 giúp anh",
        ),
        ("không chín hai tám sáu tám sáu chín sáu tám", "0928686968"),
        # Short runs stay words: "three or four years now", a 3-digit read.
        ("ba bốn năm nay rồi", "ba bốn năm nay rồi"),
        ("hai bảy tám", "hai bảy tám"),
        ("nạp năm mươi nghìn", "nạp năm mươi nghìn"),
    ],
)
def test_spoken_digit_runs_become_digits(text: str, converted: str) -> None:
    assert spoken_digits_to_numbers(text) == converted
