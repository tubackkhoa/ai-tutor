import cv2
import numpy as np
import pytest

from body.face.director import Signs
from body.face.pose import ExpressionLibrary, Face
from body.face.screen import FACE_HEIGHT, PairingCard, Screen, View


@pytest.fixture
def face() -> Face:
    face = Face(ExpressionLibrary.load())
    face.update()
    return face


@pytest.mark.parametrize("size", [(600, 1024), (1200, 2048), (480, 800), (320, 480)])
def test_a_phone_can_read_the_pairing_card(face: Face, size) -> None:
    picture = np.zeros((*size, 3), dtype=np.uint8)
    card = PairingCard("042913", "http://192.168.1.70:8000")
    Screen().paint(picture, face, View(pairing=card))
    text, *_ = cv2.QRCodeDetector().detectAndDecode(picture)
    assert text == "http://192.168.1.70:8000/#042913"


def test_words_and_signs_are_painted_over_the_face(face: Face) -> None:
    screen = Screen()
    plain, full = (np.zeros((600, 1024, 3), dtype=np.uint8) for _ in range(2))
    screen.paint(plain, face, View())
    screen.paint(
        full, face, View(subtitle="Chào bạn nhỏ nhé!", signs=Signs(microphone=True))
    )
    changed = (plain != full).any(axis=2)
    assert changed[:80, :400].any() and changed[480:].any()
    assert not changed[100:490].any()


def test_no_mouth_reaches_the_words_below() -> None:
    screen, clock = Screen(), [0.0]
    library = ExpressionLibrary.load()
    picture = np.zeros((600, 1024, 3), dtype=np.uint8)
    for name in library.expressions:
        face = Face(library, now=lambda: clock[0], chance=lambda: 0.5)
        face.express(name, 3)
        face.mouth_level = 1.0
        for _ in range(40):
            clock[0] += 1 / 60
            face.update()
            screen.paint(picture, face, View())
            # Not cut off at the edge of its part of the screen either.
            assert (picture[int(600 * FACE_HEIGHT) - 1 :] == 255).all(), name


def test_a_full_subtitle_line_fits_the_screen(face: Face) -> None:
    screen = Screen()
    for height, width in ((600, 1024), (480, 800), (1080, 1920)):
        line = "Ngày xửa ngày xưa, ở một khu rừng nọ có chú thỏ con rất hay cười " * 3
        line = line[: screen.subtitle_limit(width, height)]
        assert (
            screen._text(line, screen._subtitle_size(height), (0, 0, 0)).get_width()
            <= width
        )
