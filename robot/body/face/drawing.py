"""Draws a face into an RGB picture with OpenCV; needs no window or GPU.

Shapes and sizes are those of DORA's design: coordinates are in a square of 370
units around the middle of the picture.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from body.face.pose import Face, clamp, lerp

DRAWING_SIZE = 370
INK = (7, 22, 50)
PAPER = (255, 255, 255)
BLUSH = (174, 0, 146)
BAR_TONES = ((23, 103, 197), (221, 146, 0), (237, 40, 62))
# Fixed-point fractions of a pixel, for smooth movement.
SHIFT = 4
CURVE_STEPS = 24
_T = np.linspace(0, 1, CURVE_STEPS + 1)[:, None]
_CIRCLE = np.array(
    [
        (math.cos(angle), math.sin(angle))
        for angle in np.linspace(0, 2 * math.pi, 128, endpoint=False)
    ]
)


def _quadratic(start, control, end) -> np.ndarray:
    a, b, c = (np.array(point, dtype=float) for point in (start, control, end))
    return (1 - _T) ** 2 * a + 2 * (1 - _T) * _T * b + _T**2 * c


def _cubic(start, first, second, end) -> np.ndarray:
    a, b, c, d = (np.array(point, dtype=float) for point in (start, first, second, end))
    return (
        (1 - _T) ** 3 * a
        + 3 * (1 - _T) ** 2 * _T * b
        + 3 * (1 - _T) * _T**2 * c
        + _T**3 * d
    )


def _ellipse(x: float, y: float, width: float, height: float) -> np.ndarray:
    return _CIRCLE * (width, height) + (x, y)


class _Pen:
    """Maps drawing units to pixels, with the tilt and size of the head."""

    def __init__(self, picture: np.ndarray, x, y, turn, zoom, unit) -> None:
        self.picture = picture
        # Line widths are whole pixels, so they do not follow DORA's breathing:
        # they would jump by one now and then.
        self._unit = unit
        cos, sin = math.cos(turn) * zoom, math.sin(turn) * zoom
        self._matrix = np.array([(cos, sin), (-sin, cos)])
        self._origin = np.array((x, y))

    def _pixels(self, points: np.ndarray) -> np.ndarray:
        placed = points @ self._matrix + self._origin
        # cv2 puts whole numbers in the middle of a pixel, a canvas on its edge.
        return np.round((placed - 0.5) * (1 << SHIFT)).astype(np.int32)

    def fill(self, points: np.ndarray, color) -> None:
        cv2.fillPoly(self.picture, [self._pixels(points)], color, cv2.LINE_AA, SHIFT)

    def tint(self, points: np.ndarray, color) -> None:
        """Colors the paper only; ink that is already there stays."""
        pixels = self._pixels(points)
        left, top = np.maximum((pixels.min(axis=0) >> SHIFT) - 1, 0)
        right, bottom = (pixels.max(axis=0) >> SHIFT) + 2
        patch = self.picture[top:bottom, left:right]
        layer = np.full_like(patch, 255)
        shifted = pixels - np.array((left, top), dtype=np.int32) * (1 << SHIFT)
        cv2.fillPoly(layer, [shifted.astype(np.int32)], color, cv2.LINE_AA, SHIFT)
        np.minimum(patch, layer, out=patch)

    def stroke(
        self, points: np.ndarray, width: float, color, *, closed: bool = False
    ) -> None:
        """Round ends and corners."""
        cv2.polylines(
            self.picture,
            [self._pixels(points)],
            closed,
            color,
            # OpenCV draws smooth lines about one pixel wider than asked.
            max(1, round(width * self._unit) - 1),
            cv2.LINE_AA,
            SHIFT,
        )


def draw_face(
    picture: np.ndarray, face: Face, *, drawing_size: float = DRAWING_SIZE
) -> None:
    """Paint the whole picture (height, width, 3): paper and the face.

    A smaller ``drawing_size`` leaves less room around the face.
    """
    height, width = picture.shape[:2]
    unit = min(width, height) / drawing_size
    pose = face.pose
    picture.fill(PAPER[0])
    breathe = math.sin(face.time / 4 * 2 * math.pi) * 0.012
    pen = _Pen(
        picture,
        width / 2,
        height / 2 + (face.offset["dy"] + 4) * unit,
        math.radians(pose["tilt"] + face.offset["rot"]),
        unit * (1 + breathe + pose["lean"] * 0.06 + face.offset["scale"]),
        unit,
    )
    for side, eye, brow in ((-1, "eyeL", "browL"), (1, "eyeR", "browR")):
        _draw_eye(
            pen, pose, side, clamp(pose[eye] * face.eyes_open, 0, 1.5), pose[brow]
        )
        _draw_blush(pen, pose, side)
    _draw_mouth(pen, pose, face.mouth_level)


def _draw_eye(pen: _Pen, pose, side: int, opened: float, brow: float) -> None:
    height = 46 * opened
    gaze_x, gaze_y, smile = pose["gazeX"], pose["gazeY"], pose["eyeSmile"]
    middle = np.array((side * 82, -30))
    if height < 7:
        # Closed: one stroke, arched upwards when the eyes smile.
        lid = _quadratic((-34, 0), (0, -26 if smile > 0.2 else 14), (34, 0))
        pen.stroke(lid + middle, 9, INK)
    else:
        x, y = gaze_x * 16, gaze_y * 12
        pen.fill(_ellipse(x, y, 33 * math.sqrt(pose["pupil"]), height) + middle, INK)
        light = 8 * pose["pupil"] * min(1, opened)
        pen.fill(
            _ellipse(gaze_x * 24 + 11, gaze_y * 18 - height * 0.38, light, light)
            + middle,
            PAPER,
        )
        if smile > 0.03:
            # The lower lid rises with a smile.
            lid = _ellipse(x, y + height * (1.75 - smile * 0.95), 56, height * 0.95)
            pen.fill(lid + middle, PAPER)
    brow_y = -66 - brow * 20 - max(0, opened - 1) * 22
    inner = pose["browTilt"] * 15
    line = _quadratic(
        (-side * 27, brow_y + inner), (0, brow_y - 8), (side * 27, brow_y - inner * 0.6)
    )
    pen.stroke(line + middle, 8, INK)


def _draw_blush(pen: _Pen, pose, side: int) -> None:
    if pose["blush"] <= 0.03:
        return
    amount = pose["blush"] * 0.28
    tint = tuple(
        lerp(paper, blush, amount) for paper, blush in zip(PAPER, BLUSH, strict=True)
    )
    pen.tint(_ellipse(side * 122, 40, 27, 15), tint)


def _draw_mouth(pen: _Pen, pose, level: float) -> None:
    """One outline for every mouth, from a line to a grin to a round "oh"."""
    opened = max(pose["mouthOpen"], level * 0.9)
    curve = pose["mouthCurve"] * 34
    skew = pose["mouthSkew"] * 13
    middle = 78
    corner = middle - curve * 0.4
    roundness = clamp((0.3 - pose["mouthCurve"]) / 0.3, 0, 1)
    width = 52 * pose["mouthWidth"] * (1 - 0.38 * roundness * min(1, opened / 0.3))
    handle = width * lerp(1 / 3, 1, roundness)
    smile_y = lerp(corner, middle + curve, 2 / 3)
    grin, oval = opened * 92 * 2 / 3, opened * 46 * 4 / 3
    upper_y = lerp(smile_y, smile_y - oval, roundness)
    # A wide-open grin has a full lower lip, not a point.
    lower_x = width * lerp(1 / 3 + 0.4 * min(1, opened / 0.4), 1, roundness)
    lower_y = lerp(smile_y + grin, smile_y + oval, roundness)
    left, right = (-width, corner + skew), (width, corner - skew)
    upper = _cubic(left, (-handle, upper_y), (handle, upper_y), right)
    if opened <= 0.02:
        pen.stroke(upper, 9, INK)
        return
    lower = _cubic(right, (lower_x, lower_y), (-lower_x, lower_y), left)
    outline = np.vstack((upper, lower[1:-1]))
    pen.fill(outline, INK)
    pen.stroke(outline, 9, INK, closed=True)


def draw_bars(picture: np.ndarray, face: Face) -> None:
    """What the microphone hears, along the bottom of the picture."""
    if not face.bars:
        return
    height, width = picture.shape[:2]
    unit = min(width, height) / DRAWING_SIZE
    span = min(width * 0.72, 420 * unit)
    step = span / len(face.bars)
    bar = max(1.0, step * 0.5)
    bottom = round(height - 5 * unit)
    for index, level in enumerate(face.bars):
        left = (width - span) / 2 + index * step + (step - bar) / 2
        top = round(bottom - (2 + clamp(level, 0, 1) * 26) * unit)
        picture[top:bottom, round(left) : round(left + bar)] = BAR_TONES[face.bar_tone]
