"""Checks on uploaded login recordings before any model or decoder sees them."""

from __future__ import annotations

import io
import wave

FRAME_COUNT = 6
MIN_CLIP_SECONDS = 1.0
MAX_CLIP_SECONDS = 12.0
MIN_SIDE = 160
MAX_SIDE = 1280


def check_clip(audio: bytes) -> None:
    """Only what the login page sends: no general decoder runs on a stranger's file."""
    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            shape = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
            size = len(wav.readframes(wav.getnframes()))
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("The recording is not a WAV file.") from exc
    if shape != (1, 2, 16_000) or size % 2:
        raise ValueError("The recording must be 16 kHz mono PCM16.")
    if not MIN_CLIP_SECONDS <= size / 32_000 <= MAX_CLIP_SECONDS:
        raise ValueError("The recording is too short or too long.")


def check_frame(image: bytes) -> None:
    """A small file can claim a gigantic picture, so read its size before decoding."""
    width, height = _jpeg_size(image)
    if not (MIN_SIDE <= width <= MAX_SIDE and MIN_SIDE <= height <= MAX_SIDE):
        raise ValueError("The picture is too small or too large.")


def _jpeg_size(image: bytes) -> tuple[int, int]:
    if not image.startswith(b"\xff\xd8"):
        raise ValueError("The picture is not a JPEG file.")
    at = 2
    while at + 9 <= len(image) and image[at] == 0xFF:
        marker = image[at + 1]
        if marker == 0xFF:  # padding
            at += 1
            continue
        # Browsers write baseline files; progressive ones can take far longer.
        if marker in {0xC0, 0xC1}:
            height = int.from_bytes(image[at + 5 : at + 7], "big")
            width = int.from_bytes(image[at + 7 : at + 9], "big")
            return width, height
        length = int.from_bytes(image[at + 2 : at + 4], "big")
        if 0xC2 <= marker <= 0xCF and marker != 0xC4 or marker < 0xC0 or length < 2:
            break
        at += 2 + length
    raise ValueError("The picture is not a baseline JPEG file.")
