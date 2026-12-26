"""Turns what happens in a conversation into what the face shows.

The phase, short expressions in time with the voice, the mouth, and lasting signs.
No screen and no sound card: the clock and the loudspeaker are injected. Every
method runs on the thread that draws.
"""

from __future__ import annotations

import math
import random
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from body.face.pose import Face

NEVER = -math.inf
# The picture should arrive a little before the sound.
CUE_LEAD_S = 0.04
# A cue this late is dropped: no late reactions.
CUE_TOO_LATE_S = 1.0
THINKING_CLEARER_S = 1.0
THINKING_LONG_S = 10.0
ENGROSSED_AFTER_S = 4.0
SLEEP_AFTER_S = 5 * 60.0
GLANCE_S = 4.0
UNSURE_S = 2.0
NOISE_HOLD_S = 2.0
# Without a new microphone frame for this long nobody is being heard.
MIC_STALE_S = 0.3
# The room still carries DORA's own voice for a moment.
ECHO_TAIL_S = 0.4
SUBTITLE_LINGER_S = 2.5
# Someone may be hurt or in danger: never covered by a cheerful reflex.
CARE = frozenset({"concerned", "serious", "empathetic", "comforting", "sorry"})
REFLEXES = frozenset({"attentive", "obedient"})
NOISY = 5.0
TOO_NOISY = 7.5
# RMS of an ordinary voice at the microphone, to relate the noise floor to.
VOICE_RMS = 0.06
BAR_COUNT = 32
BAR_STEP_S = 0.04
# Reading pace until the whole reply has been synthesized.
CHARS_PER_SECOND = 14

STATE_LABELS = {
    "idle": "DORA đang chờ bạn",
    "listening": "DORA đang nghe",
    "thinking": "DORA đang suy nghĩ",
    "speaking": "DORA đang nói",
    "unsure": "DORA chưa rõ",
    "sleeping": "DORA đang ngủ",
}


class Voice(Protocol):
    """What the face needs to know about the loudspeaker."""

    # When the next sound will be heard, on the clock below.
    next_start: float
    total_seconds: float
    # The whole reply has been handed over.
    finished: bool

    def clock(self) -> float | None: ...

    def level(self) -> float: ...


@dataclass(frozen=True, slots=True)
class Cue:
    id: str
    intensity: int
    sentence: int
    # When to show it, on the voice's clock.
    at: float | None


@dataclass(frozen=True, slots=True)
class Signs:
    microphone: bool = False
    offline: bool = False
    # 0 fine, 1 noisy, 2 too noisy.
    hard_to_hear: int = 0


class Director:
    def __init__(
        self,
        face: Face,
        voice: Voice,
        *,
        now: Callable[[], float] = time.monotonic,
        chance: Callable[[], float] = random.random,
        on_state: Callable[[str], None] = lambda state: None,
    ) -> None:
        self.face = face
        self._voice = voice
        self._now = now
        self._chance = chance
        self._on_state = on_state
        self.state = "idle"
        self.hearing = False
        self.waiting = False
        self.speaking = False
        self._waiting_since = 0.0
        self._quiet_at = NEVER
        self._last_activity = now()
        self._called_until = NEVER
        self._reflex_until = NEVER
        self._unsure_until = NEVER
        self._glance_since: float | None = None
        self._obedient_due = False
        self._next_engrossed = 0.0
        self._cues: deque[Cue] = deque()
        self._last_cue: Cue | None = None
        self._mouth = 0.0
        self._last_tick = now()
        self._mic_on = False
        self._mic_at = NEVER
        self._mic_level = 0.0
        self._mic_history: deque[float] = deque(
            [0.0] * (BAR_COUNT // 2), maxlen=BAR_COUNT // 2
        )
        self._bars_at = now()
        self._noise_level = 0
        self._noise_since = NEVER
        self._offline = False
        self.subtitle_max = 60
        self._user_words = ""
        self._reply = ""
        self._subtitle_index = 0

    # ---- What happened ---------------------------------------------------

    def woke_up(self) -> None:
        self._active()
        self._settle()
        self.face.express("greeting", 2)

    def asked_to_show(self, name: str) -> None:
        """The phone asked for this face."""
        self._active()
        self._settle()
        self.face.express(name, 3)

    def microphone(self, on: bool) -> None:
        self._mic_on = on
        if on:
            self._active()
        else:
            self.hearing = False
            self._mic_level = 0.0
            self._noise_level = 0
            self.face.bars = []
        self._settle()

    def mic_frame(self, level: float, noise_floor: float, speaking: bool) -> None:
        """Level 0 to 1, the quiet level of the room (RMS), a voice or not."""
        now = self._now()
        self._mic_at = now
        own_voice = self._hears_itself(now)
        self._mic_level = 0.0 if own_voice and not speaking else level
        if not own_voice:
            self._set_noise(min(10.0, noise_floor / VOICE_RMS * 10), now)
        if speaking:
            self._listening()
        elif self.hearing:
            self._speech_ended()

    def turn_sent(self) -> None:
        """A turn is on its way and replaces the one before it."""
        self.hearing = False
        self.speaking = False
        self.waiting = True
        self._waiting_since = self._now()
        self._unsure_until = NEVER
        self._called_until = NEVER
        self._glance_since = None
        self._obedient_due = False
        self._user_words = ""
        self._reply = ""
        self._subtitle_index = 0
        self._clear_cues()
        self._active()
        self._settle()

    def heard(self, text: str) -> None:
        self._user_words = text

    def reply_text(self, text: str) -> None:
        self._reply = text

    def name_called(self) -> None:
        self._active()
        self._called_until = self._now() + self.face.hold_s("attentive")
        self._obedient_due = True
        self._reflex("attentive")
        self._settle()

    def expression(
        self,
        name: str,
        intensity: int = 2,
        sentence: int = 0,
        at: float | None = None,
    ) -> None:
        """The label for one sentence, just before its sound.

        ``at`` is when that sound will be heard, on the voice's clock; None is now.
        """
        if self._obedient_due:
            # The reply to a call opens with "Dạ"; a warning still looks like one.
            if name not in CARE:
                name, intensity = "obedient", 2
            self._obedient_due = False
        if at is not None and self.speaking:
            self._cues.append(Cue(name, intensity, sentence, at))
            self._run_cues()
        else:
            self._show(Cue(name, intensity, sentence, None))

    def voice_started(self) -> None:
        self.waiting = False
        self.speaking = True
        if self._obedient_due:
            self.expression("obedient")
        self._active()
        self._settle()

    def quiet(self, *, cut_off: bool = False) -> None:
        """No more sound from DORA; ``cut_off`` when stopped or replaced."""
        if self.speaking:
            self._quiet_at = self._now()
        self.speaking = False
        self.waiting = False
        # After the last word a smile fades by itself; a cut-off one stops at once.
        if cut_off:
            self._clear_cues()
        else:
            self._cues.clear()
        self._active()
        self._settle()

    def ignored(self, reason: str | None) -> None:
        """Nothing to answer; ``reason`` as in the turn's EmptyTranscript."""
        self.waiting = False
        self._called_until = NEVER
        self._obedient_due = False
        self._user_words = ""
        if reason in ("not_owner", "not_addressed"):
            self._glance_since = self._now()
        elif reason is None and self._noise_level > 0 and not self.speaking:
            self._unsure_until = self._now() + UNSURE_S
            self.face.express("confused", 2)
        self._settle()

    def offline(self, down: bool) -> None:
        self._offline = down

    # ---- Every frame -----------------------------------------------------

    def tick(self) -> None:
        now = self._now()
        dt = min(0.1, max(0.0, now - self._last_tick))
        self._last_tick = now
        if now - self._mic_at > MIC_STALE_S:
            self._mic_level = 0.0
            if self.hearing:
                self._speech_ended()
        if self.hearing or self.waiting or self.speaking:
            self._last_activity = now
        self._run_cues()
        self._settle()
        self._keep_in_state(now)
        self._move_mouth(dt)
        self._move_bars(now)
        self.face.update()

    @property
    def signs(self) -> Signs:
        return Signs(self._mic_on, self._offline, self._noise_level)

    def subtitle(self) -> str:
        if self.hearing:
            return ""
        now = self._now()
        if self._reply and (self.speaking or now - self._quiet_at < SUBTITLE_LINGER_S):
            lines = subtitle_lines(self._reply, self.subtitle_max)
            if not lines:
                return ""
            if self.speaking:
                spoken = self._spoken_characters()
                current = next(
                    (i for i, (_, end) in enumerate(lines) if spoken < end),
                    len(lines) - 1,
                )
                self._subtitle_index = max(self._subtitle_index, current)
            return lines[min(self._subtitle_index, len(lines) - 1)][0]
        if self.waiting and self._user_words:
            lines = subtitle_lines(self._user_words, self.subtitle_max - 5)
            return f"Bạn: {lines[-1][0]}" if lines else ""
        return ""

    # ---- Inside ----------------------------------------------------------

    def _listening(self) -> None:
        self._active()
        if self.hearing:
            return
        self.hearing = True
        self._next_engrossed = self._now() + ENGROSSED_AFTER_S
        self._glance_since = None
        self._unsure_until = NEVER
        self.face.clear_expression()
        self._settle()

    def _speech_ended(self) -> None:
        self.hearing = False
        self._active()
        self._settle()

    def _phase(self, now: float) -> str:
        if self.hearing or (now < self._called_until and not self.speaking):
            return "listening"
        if self.waiting:
            long_wait = now - self._waiting_since >= THINKING_LONG_S
            return "unsure" if long_wait else "thinking"
        if self.speaking:
            return "speaking"
        if now < self._unsure_until:
            return "unsure"
        return "idle" if now - self._last_activity < SLEEP_AFTER_S else "sleeping"

    def _settle(self) -> None:
        state = self._phase(self._now())
        if state == self.state:
            return
        previous, self.state = self.state, state
        # These two belong to the phase that was showing them.
        showing = self.face.showing.id if self.face.showing else None
        if (previous, showing) in (
            ("thinking", "thinking"),
            ("listening", "engrossed"),
        ) or state == "sleeping":
            self.face.clear_expression()
        self.face.set_base(state)
        self._on_state(state)

    def _keep_in_state(self, now: float) -> None:
        if (
            self.state == "thinking"
            and now - self._waiting_since >= THINKING_CLEARER_S
            and self.face.showing is None
        ):
            self.face.express("thinking", 3)
        if self.hearing and now >= self._next_engrossed:
            self.face.express("engrossed", 2)
            self._next_engrossed = now + 3 + self._chance() * 2
        self._glance(now)

    def _glance(self, now: float) -> None:
        # Someone spoke, but not to DORA: a slow look to both sides, then rest.
        since = self._glance_since
        if since is None or now - since >= GLANCE_S or self.state != "idle":
            self._glance_since = None
            self.face.gaze = None
            return
        self.face.gaze = (math.sin((now - since) / GLANCE_S * 2 * math.pi) * 0.7, 0.0)

    def _reflex(self, name: str) -> None:
        self._reflex_until = self._now() + self.face.hold_s(name)
        self.face.express(name, 3)

    def _run_cues(self) -> None:
        clock = self._voice.clock()
        if clock is None:
            return
        while self._cues and clock >= self._cues[0].at - CUE_LEAD_S:
            cue = self._cues.popleft()
            if clock - cue.at <= CUE_TOO_LATE_S:
                self._show(cue)

    def _show(self, cue: Cue) -> None:
        last = self._last_cue
        repeated = (
            cue.id != "neutral"
            and last is not None
            and last.id == cue.id
            and last.sentence == cue.sentence - 1
        )
        covered = (
            self._now() < self._reflex_until
            and cue.id not in REFLEXES
            and cue.id not in CARE
        )
        if repeated or covered:
            return
        self._last_cue = cue
        if cue.id in REFLEXES:
            self._reflex(cue.id)
        else:
            self.face.express(cue.id, cue.intensity)

    def _clear_cues(self) -> None:
        self._cues.clear()
        self._last_cue = None
        self._reflex_until = NEVER
        self.face.clear_expression()

    def _active(self) -> None:
        self._last_activity = self._now()

    def _move_mouth(self, dt: float) -> None:
        # Opens fast and closes softly, but shuts at once when sound stops.
        level = self._voice.level() if self.speaking else 0.0
        seconds = 0.018 if level > self._mouth else 0.022 if level == 0 else 0.039
        self._mouth += (level - self._mouth) * (1 - math.exp(-dt / seconds))
        if self._mouth < 0.01:
            self._mouth = 0.0
        self.face.mouth_level = self._mouth

    def _hears_itself(self, now: float) -> bool:
        return self.speaking or now - self._quiet_at < ECHO_TAIL_S

    def _move_bars(self, now: float) -> None:
        """The newest level is in the middle and travels outwards."""
        if not self._mic_on:
            return
        self._bars_at = max(self._bars_at, now - BAR_STEP_S * BAR_COUNT)
        while now - self._bars_at >= BAR_STEP_S:
            self._bars_at += BAR_STEP_S
            self._mic_history.appendleft(min(1.0, self._mic_level))
        self.face.bars = [*reversed(self._mic_history), *self._mic_history]
        self.face.bar_tone = self._noise_level

    def _set_noise(self, index: float, now: float) -> None:
        level = 2 if index > TOO_NOISY else 1 if index >= NOISY else 0
        if level != self._noise_level and now - self._noise_since >= NOISE_HOLD_S:
            self._noise_level = level
            self._noise_since = now

    def _spoken_characters(self) -> float:
        clock = self._voice.clock()
        if clock is None:
            return 0.0
        total = self._voice.total_seconds
        seconds = max(0.0, total - max(0.0, self._voice.next_start - clock))
        if self._voice.finished and total > 0:
            return seconds / total * len(self._reply)
        return seconds * CHARS_PER_SECOND


def subtitle_lines(text: str, limit: int) -> list[tuple[str, float]]:
    """Single lines, broken at sentences first and then at words.

    With each line comes the character of ``text`` at which it ends.
    """
    lines: list[str] = []
    for sentence in re.findall(r"[^.!?…\n]*[.!?…\n]+|[^.!?…\n]+$", text):
        line = ""
        for word in sentence.split():
            if line and len(line) + 1 + len(word) > limit:
                lines.append(line)
                line = ""
            line = f"{line} {word}" if line else word
        if line:
            lines.append(line)
    length = sum(len(line) + 1 for line in lines) or 1
    ends, offset = [], 0
    for line in lines:
        offset += len(line) + 1
        ends.append((line, offset / length * len(text)))
    return ends
