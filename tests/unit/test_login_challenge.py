from __future__ import annotations

import io
import wave
from itertools import combinations
from random import Random

import numpy as np
import pytest

from tutor.adapters.identity.opencv_faces import _turn
from tutor.application.login_capture import check_clip, check_frame
from tutor.domain.login_challenge import (
    DEEDS,
    PLACES,
    SUBJECTS,
    HeadAction,
    random_phrase,
    said_phrase,
    turned_head,
)

LEFT, RIGHT = HeadAction.TURN_LEFT, HeadAction.TURN_RIGHT
PHRASE = "mèo con nằm ngủ trên mái nhà"


def test_phrases_have_six_to_eight_words() -> None:
    rng = Random(1)
    for _ in range(200):
        assert 6 <= len(random_phrase(rng).split()) <= 8


def test_no_phrase_passes_for_another_one() -> None:
    """Else a recording of one phrase would answer other challenges too."""
    rest = {0: "{} nằm ngủ trên mái nhà", 1: "mèo con {} trên mái nhà"}
    rest[2] = "mèo con nằm ngủ {}"
    for slot, words in enumerate((SUBJECTS, DEEDS, PLACES)):
        for one, other in combinations(words, 2):
            pair = rest[slot].format(one), rest[slot].format(other)
            assert not said_phrase(*pair) and not said_phrase(*reversed(pair)), pair


@pytest.mark.parametrize(
    ("transcript", "passes"),
    [
        ("Mèo con nằm ngủ, trên mái nhà.", True),
        ("mèo con nằm ngủ trên máy nhà", True),
        ("à mèo con nằm ngủ trên mái nhà", True),
        ("mèo con nằm ngồi trên máy nhà", False),
        ("mèo con nằm ngủ", False),
        ("mèo con nằm ngủ trên mái nhà em bé ca hát dưới gốc cây", False),
        ("", False),
    ],
)
def test_one_word_in_seven_may_be_wrong(transcript: str, passes: bool) -> None:
    assert said_phrase(PHRASE, transcript) is passes


@pytest.mark.parametrize(
    ("turns", "action", "passes"),
    [
        ([0.0, 0.02, 0.05, 0.1, 0.3, 0.35], LEFT, True),
        ([0.0, -0.02, -0.05, -0.1, -0.3, -0.35], RIGHT, True),
        ([0.0, 0.0, 0.0, 0.0, 0.3, 0.3], RIGHT, False),
        ([0.01] * 6, LEFT, False),  # one picture six times
        ([0.3] * 6, LEFT, False),
        ([0.3, 0.3, 0.0, 0.0, 0.0, 0.0], LEFT, False),  # backwards
        ([0.0, 0.0, 0.1, 0.2, 0.2, 0.24], LEFT, False),
        ([0.0, 0.0, -0.3, 0.0, 0.3, 0.3], LEFT, False),  # tries both sides
        ([], LEFT, False),
    ],
)
def test_the_head_must_turn_from_front_to_the_side(turns, action, passes) -> None:
    assert turned_head(turns, action) is passes


def test_turn_is_measured_along_the_eyes() -> None:
    def face(right_eye, left_eye, nose):
        return np.array([0, 0, 9, 9, *right_eye, *left_eye, *nose, 0, 0, 0, 0, 1.0])

    assert _turn(face((10, 20), (50, 20), (30, 40))) == pytest.approx(0)
    # The person's left is on the right side of an unmirrored picture.
    assert _turn(face((10, 20), (50, 20), (42, 40))) == pytest.approx(0.3)
    assert _turn(face((10, 20), (50, 20), (18, 40))) == pytest.approx(-0.3)
    # The same turned head, tilted by 90 degrees.
    assert _turn(face((20, 10), (20, 50), (0, 42))) == pytest.approx(0.3)


def _wav(seconds: float = 3.0, *, rate: int = 16_000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\0\0" * channels * int(rate * seconds))
    return buffer.getvalue()


def test_only_short_plain_wav_files_are_accepted() -> None:
    check_clip(_wav())
    for clip in (
        b"",
        b"OggS" + b"0" * 5_000,
        _wav()[:100],
        _wav(0.5),
        _wav(13),
        _wav(rate=48_000),
        _wav(channels=2),
    ):
        with pytest.raises(ValueError):
            check_clip(clip)


def _jpeg(width: int, height: int, marker: int = 0xC0) -> bytes:
    size = height.to_bytes(2, "big") + width.to_bytes(2, "big")
    app0 = b"\xff\xe0\x00\x04ab"
    return b"\xff\xd8" + app0 + bytes((0xFF, marker, 0, 17, 8)) + size + b"0" * 20


def test_pictures_are_checked_before_decoding() -> None:
    check_frame(_jpeg(640, 480))
    for picture in (
        b"",
        b"\x89PNG" + b"0" * 50,
        b"\xff\xd8",
        b"\xff\xd8" + b"\xff" * 5_000,
        b"\xff\xd8\xff\xe0\x00\x00" + b"0" * 50,
        _jpeg(65_000, 65_000),
        _jpeg(20, 20),
        _jpeg(640, 480, marker=0xC2),  # progressive
    ):
        with pytest.raises(ValueError):
            check_frame(picture)
