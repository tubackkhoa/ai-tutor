"""Composes the robot's screen: face, one line of words, signs, the pairing card."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pygame

from body.face.director import Signs
from body.face.drawing import INK, PAPER, draw_bars, draw_face
from body.face.pose import Face

FONT = Path(__file__).resolve().parents[2] / "assets/fonts/BeVietnamPro-Medium.ttf"
AMBER = (150, 95, 0)
RED = (190, 25, 45)
SOFT = (90, 98, 115)
# The face keeps this part of the height, and less room around it: below it are
# the words and the microphone bars, which must never cover the mouth.
FACE_HEIGHT = 0.83
FACE_DRAWING_SIZE = 325
# Part of the width that stays with the face while the card shows.
FACE_SHARE = 0.56


@dataclass(frozen=True, slots=True)
class PairingCard:
    code: str
    address: str

    @property
    def link(self) -> str:
        # After "#", so the code never reaches a server log.
        return f"{self.address}/#{self.code}"


@dataclass(frozen=True, slots=True)
class View:
    subtitle: str = ""
    signs: Signs = field(default_factory=Signs)
    pairing: PairingCard | None = None


class Screen:
    """Paints into a picture (height, width, 3); needs no window."""

    def __init__(self) -> None:
        pygame.font.init()
        self._fonts: dict[int, pygame.font.Font] = {}
        self._texts: dict[tuple, pygame.Surface] = {}
        self._qr: tuple[str, np.ndarray] | None = None

    def subtitle_limit(self, width: int, height: int) -> int:
        """How many characters fit on one line."""
        return max(16, int(width * 0.92 / (self._subtitle_size(height) * 0.56)))

    def paint(self, picture: np.ndarray, face: Face, view: View) -> None:
        height, width = picture.shape[:2]
        if view.pairing is not None:
            split = int(width * FACE_SHARE)
            draw_face(picture[:, :split], face)
            picture[:, split:] = 255
            self._draw_card(picture, split, view.pairing)
        else:
            top = int(height * FACE_HEIGHT)
            draw_face(picture[:top], face, drawing_size=FACE_DRAWING_SIZE)
            picture[top:] = 255
            draw_bars(picture, face)
        surface = pygame.image.frombuffer(picture, (width, height), "RGB")
        self._draw_signs(surface, view.signs, height)
        if view.subtitle and view.pairing is None:
            size = self._subtitle_size(height)
            text = self._text(view.subtitle, size, INK)
            surface.blit(
                text,
                ((width - text.get_width()) // 2, int(height * FACE_HEIGHT)),
            )

    def _draw_signs(self, surface: pygame.Surface, signs: Signs, height: int) -> None:
        size = max(14, height // 28)
        words = []
        if signs.microphone:
            words.append(("Micro đang mở", AMBER))
        if signs.offline:
            words.append(("Mất kết nối mạng", RED))
        if signs.hard_to_hear:
            tone = RED if signs.hard_to_hear == 2 else AMBER
            words.append(("Ồn quá, mình khó nghe", tone))
        left = top = size
        for word, color in words:
            text = self._text(word, size, color)
            radius = size // 4
            middle = top + text.get_height() // 2
            pygame.draw.circle(surface, color, (left + radius, middle), radius)
            surface.blit(text, (left + size, top))
            left += size * 2 + text.get_width()

    def _draw_card(self, picture: np.ndarray, left: int, card: PairingCard) -> None:
        height, width = picture.shape[:2]
        room = width - left
        side = min(int(height * 0.46), int(room * 0.8))
        size = max(13, height // 27)
        middle = left + room // 2
        # Whole pixels per module, or cameras cannot read it.
        code = self._qr_picture(card.link)
        step = max(1, side // len(code))
        code = np.kron(code, np.ones((step, step), dtype=np.uint8))
        top = int(height * 0.17)
        x = middle - len(code) // 2
        picture[top : top + len(code), x : x + len(code)] = code[:, :, None]

        surface = pygame.image.frombuffer(picture, (width, height), "RGB")
        lines = (
            (int(height * 0.07), "Quét bằng điện thoại cùng Wi-Fi", size, INK),
            (top + len(code) + size // 2, "hoặc mở", size, SOFT),
            (top + len(code) + size * 2, card.address, size, INK),
            (top + len(code) + int(size * 3.7), "rồi nhập mã", size, SOFT),
            (
                top + len(code) + int(size * 5),
                f"{card.code[:3]} {card.code[3:]}",
                size * 2,
                INK,
            ),
        )
        for y, words, text_size, color in lines:
            text = self._text(words, text_size, color)
            surface.blit(text, (middle - text.get_width() // 2, y))

    def _qr_picture(self, link: str) -> np.ndarray:
        if self._qr is None or self._qr[0] != link:
            self._qr = (link, cv2.QRCodeEncoder.create().encode(link))
        return self._qr[1]

    def _subtitle_size(self, height: int) -> int:
        return max(16, height // 20)

    def _text(self, words: str, size: int, color) -> pygame.Surface:
        key = (words, size, color)
        if key not in self._texts:
            if len(self._texts) > 60:
                self._texts.clear()
            font = self._fonts.setdefault(size, None) or pygame.font.Font(FONT, size)
            self._fonts[size] = font
            self._texts[key] = font.render(words, True, color, PAPER)
        return self._texts[key]
