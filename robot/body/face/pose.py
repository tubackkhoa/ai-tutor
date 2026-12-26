"""The parametric face: a handful of numbers that say how DORA looks right now.

Knows nothing about turns, sound or the screen. The director decides what to show
and when; ``drawing`` turns the numbers into a picture.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULTS_FILE = Path(__file__).resolve().parents[2] / "assets" / "expressions.json"

PARAM_RANGES: dict[str, tuple[float, float]] = {
    "eyeL": (0, 1.5),
    "eyeR": (0, 1.5),
    "eyeSmile": (0, 1),
    "pupil": (0.5, 1.5),
    "browL": (-1, 1),
    "browR": (-1, 1),
    # Negative raises the inner ends (care), positive lowers them (focus).
    "browTilt": (-1, 1),
    "gazeX": (-1, 1),
    # Negative looks up.
    "gazeY": (-1, 1),
    # DORA is never sad: the mouth may flatten but not turn down.
    "mouthCurve": (-0.15, 1),
    "mouthOpen": (0, 1),
    "mouthWidth": (0.4, 1.3),
    "mouthSkew": (-1, 1),
    "tilt": (-15, 15),
    "lean": (-1, 1),
    "blush": (0, 1),
}

# The interaction phase. Only what differs from the defaults.
BASE_STATES: dict[str, dict[str, float]] = {
    "idle": {},
    "listening": {
        "eyeL": 1.15,
        "eyeR": 1.15,
        "browL": 0.3,
        "browR": 0.3,
        "lean": 0.25,
        "mouthWidth": 0.85,
    },
    "thinking": {
        "gazeX": 0.45,
        "gazeY": -0.5,
        "mouthCurve": 0.05,
        "mouthWidth": 0.65,
        "browR": 0.35,
    },
    "speaking": {"mouthCurve": 0.35},
    "unsure": {
        "eyeL": 0.8,
        "eyeR": 1.1,
        "browL": -0.3,
        "browR": 0.5,
        "tilt": 8,
        "mouthCurve": 0,
    },
    "sleeping": {"eyeL": 0, "eyeR": 0, "mouthCurve": 0.2, "mouthWidth": 0.7, "tilt": 4},
}

# Short motions: offsets added to the pose, t in seconds since it started.
MOTIONS: dict[str, Callable[[float], dict[str, float]]] = {
    "none": lambda t: {},
    "slow": lambda t: {"dy": math.sin(t * 1.6) * 3},
    "bounce": lambda t: {"dy": -abs(math.sin(t * 6)) * 10 * math.exp(-t * 0.8)},
    "pop": lambda t: {"scale": 0.08 * math.exp(-t * 6)},
    "nod": lambda t: {"dy": max(0.0, math.sin(t * 5)) * 9 * math.exp(-t * 0.6)},
    "bow": lambda t: {"dy": 16 * math.sin(min(t / 0.8, 1) * math.pi)},
    "sway": lambda t: {"rot": math.sin(t * 4.2) * 5 * math.exp(-t * 0.5)},
    # 16 rad/s is 2.5 beats per second, under the limit of three.
    "shake_soft": lambda t: {"dy": math.sin(t * 16) * 2.5 * math.exp(-t * 1.2)},
}

INTENSITY = {1: 0.55, 2: 0.8, 3: 1.0}
# Time constants; a change covers 95% of its way in three of them.
EASE_S = 0.06
MOUTH_EASE_S = 0.03
MOTION_EASE_S = 0.03
BLINK_S = 0.16
BLINKS_PER_MINUTE = {"listening": 26}
USUAL_BLINKS = 17


def clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def lerp(start: float, end: float, amount: float) -> float:
    return start + (end - start) * amount


@dataclass(frozen=True, slots=True)
class Expression:
    label: str
    hold_s: float
    motion: str
    params: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class ExpressionLibrary:
    defaults: Mapping[str, float]
    expressions: Mapping[str, Expression]

    @classmethod
    def load(cls, path: Path = DEFAULTS_FILE) -> ExpressionLibrary:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            defaults=data["defaults"],
            expressions={
                name: Expression(
                    label=item["label"],
                    hold_s=item["hold_ms"] / 1000,
                    motion=item["motion"],
                    params=item["params"],
                )
                for name, item in data["expressions"].items()
            },
        )


@dataclass(frozen=True, slots=True)
class Showing:
    id: str
    expression: Expression
    strength: float
    since: float


class Face:
    """Eases the current pose towards what it should be; one ``update`` a frame."""

    def __init__(
        self,
        library: ExpressionLibrary,
        *,
        now: Callable[[], float] = time.monotonic,
        chance: Callable[[], float] = random.random,
    ) -> None:
        self.library = library
        self._now = now
        self._chance = chance
        self.pose = dict(library.defaults)
        self.offset = {"dy": 0.0, "rot": 0.0, "scale": 0.0}
        self.base = "idle"
        self.showing: Showing | None = None
        self.gaze: tuple[float, float] | None = None
        self.mouth_level = 0.0
        self.bars: list[float] = []
        # 0 normal, 1 noisy, 2 too noisy.
        self.bar_tone = 0
        self.time = now()
        self._next_blink = self.time + 2.5
        self._blink_start: float | None = None

    def set_base(self, name: str) -> None:
        if name in BASE_STATES:
            self.base = name

    def hold_s(self, name: str) -> float:
        known = self.library.expressions.get(name)
        return known.hold_s if known else 0.0

    def express(self, name: str, intensity: int = 2) -> None:
        """Intensity 1 to 3. An unknown name is neutral: back to the phase alone."""
        known = self.library.expressions.get(name)
        if name == "neutral" or known is None:
            self.showing = None
            return
        strength = INTENSITY[int(clamp(intensity, 1, 3))]
        self.showing = Showing(name, known, strength, self._now())

    def clear_expression(self) -> None:
        self.showing = None

    @property
    def eyes_open(self) -> float:
        """1 between blinks, 0 in the middle of one."""
        if self._blink_start is None:
            return 1.0
        done = (self.time - self._blink_start) / (BLINK_S / 2)
        return clamp(abs(done - 1), 0, 1)

    def target(self) -> dict[str, float]:
        pose = {**self.library.defaults, **BASE_STATES[self.base]}
        if self.gaze is not None:
            pose["gazeX"], pose["gazeY"] = self.gaze
        shown = self.showing
        if shown and self._now() - shown.since > shown.expression.hold_s:
            self.showing = shown = None
        if shown:
            for name, value in shown.expression.params.items():
                # A half-strength wink is not a wink: closed eyes always close.
                closes = name in ("eyeL", "eyeR") and value <= 0.1
                pose[name] = (
                    value if closes else lerp(pose[name], value, shown.strength)
                )
        return pose

    def update(self) -> None:
        now = self._now()
        dt = clamp(now - self.time, 0, 0.1)
        self.time = now
        goal = self.target()
        ease = 1 - math.exp(-dt / EASE_S)
        mouth_ease = 1 - math.exp(-dt / MOUTH_EASE_S)
        for name in PARAM_RANGES:
            amount = mouth_ease if name == "mouthOpen" else ease
            self.pose[name] = lerp(self.pose[name], goal[name], amount)
        # Eased, so a motion cut short by the next expression does not jump.
        shown = self.showing
        motion = MOTIONS[shown.expression.motion](now - shown.since) if shown else {}
        motion_ease = 1 - math.exp(-dt / MOTION_EASE_S)
        for name, value in self.offset.items():
            self.offset[name] = lerp(value, motion.get(name, 0.0), motion_ease)
        self._update_blink(now)

    def _update_blink(self, now: float) -> None:
        if self._blink_start is None and now >= self._next_blink:
            self._blink_start = now
        if self._blink_start is not None and now - self._blink_start > BLINK_S:
            per_minute = BLINKS_PER_MINUTE.get(self.base, USUAL_BLINKS)
            self._blink_start = None
            self._next_blink = now + 60 / per_minute * (0.5 + self._chance())
