"""What someone must say and do to log in by voice and face, and whether they did."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from enum import Enum
from random import Random

# Two entries of one list never share enough words to be taken for each other
# within MAX_WRONG_WORDS, so a recording of one phrase does not fit another one.
# No numbers and no words with two spellings: the recognizer may pick either.
SUBJECTS = (
    "mèo con",
    "chim sẻ",
    "búp bê",
    "cá heo",
    "cô giáo",
    "bà ngoại",
    "ông nội",
    "em bé",
    "đàn kiến",
    "bạn thân",
    "chú lính",
    "hàng xóm",
    "thỏ nâu",
    "bướm vàng",
    "sư tử",
    "bác sĩ",
    "anh trai",
    "chị gái",
    "lớp trưởng",
    "người thợ",
)
DEEDS = (
    "nằm ngủ",
    "ca hát",
    "nhảy múa",
    "đọc sách",
    "vẽ tranh",
    "uống nước",
    "ăn cơm",
    "thổi kèn",
    "chơi bóng",
    "ngắm trăng",
    "tưới hoa",
    "trồng cây",
    "kể chuyện",
    "đánh đàn",
    "chạy bộ",
    "tập bơi",
    "xem phim",
    "hái táo",
    "nướng bánh",
    "viết thư",
)
PLACES = (
    "trên mái nhà",
    "dưới gốc cây",
    "bên bờ sông",
    "trong khu vườn",
    "ngoài sân trường",
    "cạnh cửa sổ",
    "giữa cánh đồng",
    "sau ngọn đồi",
    "trước cổng làng",
    "gần bãi biển",
    "ở công viên",
    "trong phòng khách",
    "trên xe buýt",
    "bên lò sưởi",
    "dưới ánh đèn",
    "trong lớp học",
    "ngoài ban công",
    "gần hồ nước",
    "trên thuyền gỗ",
    "trong rừng thông",
)
MAX_WRONG_WORDS = 0.25

# How far the nose is from the middle between the eyes, in distances between the
# eyes: near 0 when facing the camera, positive when the head turns to its own left.
FACING_MAX = 0.12
TURNED_MIN = 0.25


class HeadAction(str, Enum):
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"


def random_phrase(rng: Random) -> str:
    """Seven easy words that nobody could have recorded in advance."""
    return " ".join(rng.choice(words) for words in (SUBJECTS, DEEDS, PLACES))


def said_phrase(phrase: str, transcript: str) -> bool:
    expected, heard = _words(phrase), _words(transcript)
    return _word_distance(expected, heard) <= MAX_WRONG_WORDS * len(expected)


def turned_head(turns: Sequence[float], action: HeadAction) -> bool:
    """Whether the head went from facing the camera to the requested side."""
    side = 1.0 if action is HeadAction.TURN_LEFT else -1.0
    if any(turn * side <= -TURNED_MIN for turn in turns):
        return False
    faced = False
    for turn in turns:
        if abs(turn) <= FACING_MAX:
            faced = True
        elif faced and turn * side >= TURNED_MIN:
            return True
    return False


def _words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"[\W_]+", " ", plain).split()


def _word_distance(left: Sequence[str], right: Sequence[str]) -> int:
    row = list(range(len(right) + 1))
    for i, expected in enumerate(left, 1):
        previous, row[0] = row[0], i
        for j, heard in enumerate(right, 1):
            previous, row[j] = row[j], min(
                row[j] + 1, row[j - 1] + 1, previous + (expected != heard)
            )
    return row[-1]
