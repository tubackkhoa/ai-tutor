"""What is going on around DORA: noise, who is speaking, who is in view.

Kept in memory per conversation and forgotten after a few minutes. It changes
how DORA behaves (noise reminder, speaking to a group, strangers) and never
reaches long-term memory.
"""

from __future__ import annotations

import logging
import time
import wave
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tutor.application.owner_identity import FacesSeen, OwnerIdentity, Speaker
from tutor.domain.sound import SoundLevels, measure_sound

logger = logging.getLogger(__name__)

# Background at this share of the voice level or more counts as too noisy.
TOO_NOISY_RATIO = 0.75
NOISE_REMINDER_SECONDS = 180.0
# A turn without a single clear word needs an answer sooner than a reminder.
UNHEARD_REPLY_SECONDS = 30.0
VOICES_SECONDS = 180.0
FACES_SECONDS = 45.0
MAX_CONVERSATIONS = 64

# Gipformer's mean token log-probability on Vietnamese speech in babble noise
# (2026-12-24): -0.08 in quiet, -0.17 with noise at 75% of the voice, -0.24 with
# noise as loud as the voice (then a quarter of the words are wrong).
UNCLEAR_CONFIDENCE = -0.20
SOME_NOISE_RATIO = 0.4
# Shown as the user's side of a turn DORA could not hear.
UNHEARD_TRANSCRIPT = "(không nghe rõ vì ồn)"


@dataclass(frozen=True, slots=True)
class Hearing:
    noise_ratio: float = 0.0
    speaker: Speaker | None = None
    # The recognizer's own doubt about the words (Vietnamese scale), if known.
    confidence: float | None = None

    @property
    def unclear(self) -> bool:
        return self.confidence is not None and self.confidence <= UNCLEAR_CONFIDENCE

    @property
    def too_noisy(self) -> bool:
        """Loud background, or some background and a recognizer that struggles."""
        return self.noise_ratio >= TOO_NOISY_RATIO or (
            self.noise_ratio >= SOME_NOISE_RATIO and self.unclear
        )

    @property
    def stranger(self) -> bool:
        return self.speaker is Speaker.OTHER


@dataclass(slots=True)
class _Scene:
    reminded_at: float | None = None
    voices: dict[Speaker, float] = field(default_factory=dict)
    faces: FacesSeen | None = None
    faces_at: float = 0.0


class SceneTracker:
    def __init__(
        self,
        identity: OwnerIdentity | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._identity = identity
        self._clock = clock
        self._scenes: OrderedDict[str, _Scene] = OrderedDict()

    def listen(self, wav_path: Path) -> Hearing:
        """Measure one voice turn. Never fails a turn: problems mean "unknown"."""
        try:
            levels = read_levels(wav_path)
            if levels is None:
                return Hearing()
            speaker = (
                self._identity.who_spoke(
                    wav_path,
                    voiced_seconds=levels.voiced_seconds,
                    noise_ratio=levels.noise_ratio,
                )
                if self._identity
                else None
            )
            return Hearing(noise_ratio=levels.noise_ratio, speaker=speaker)
        except Exception as exc:  # noqa: BLE001 - awareness is optional
            logger.warning("Scene listening failed: %s", type(exc).__name__)
            return Hearing()

    def look(self, conversation_id: str, image: bytes) -> FacesSeen | None:
        """Count faces in a Live Vision frame once the owner enrolled a face."""
        if self._identity is None:
            return None
        try:
            faces = self._identity.who_is_visible(image)
        except Exception as exc:  # noqa: BLE001 - awareness is optional
            logger.warning("Scene looking failed: %s", type(exc).__name__)
            return None
        if faces is not None:
            scene = self._scene(conversation_id)
            scene.faces, scene.faces_at = faces, self._clock()
        return faces

    def should_remind_noise(
        self,
        conversation_id: str,
        hearing: Hearing,
        *,
        every: float = NOISE_REMINDER_SECONDS,
    ) -> bool:
        """True at most once per ``every`` seconds, while it is too noisy."""
        if not hearing.too_noisy:
            return False
        scene, now = self._scene(conversation_id), self._clock()
        if scene.reminded_at is not None and now - scene.reminded_at < every:
            return False
        scene.reminded_at = now
        return True

    def guidance(
        self, conversation_id: str, hearing: Hearing, *, unheard: bool = False
    ) -> str:
        """Prompt lines for this turn; empty when nothing is special.

        ``unheard``: sound came in but no words could be made out.
        """
        scene, now = self._scene(conversation_id), self._clock()
        if hearing.speaker is not None:
            scene.voices[hearing.speaker] = now
        faces = scene.faces if now - scene.faces_at < FACES_SECONDS else None
        heard_other = now - scene.voices.get(Speaker.OTHER, -1e9) < VOICES_SECONDS
        others = heard_other or bool(faces and faces.count > (1 if faces.owner else 0))

        lines: list[str] = []
        if hearing.speaker is Speaker.OTHER:
            lines.append(
                "- The voice does not sound like your owner. Be friendly to this "
                "person as someone new, do not call them by the owner's name, and "
                "do not reveal anything personal about the owner. Asked about it, "
                "say that this is for the owner to tell; do not guess, hint or "
                "claim that you know nothing. If it comes up naturally, ask once "
                "what to call them."
            )
        elif hearing.speaker is Speaker.OWNER:
            lines.append("- The voice is your owner's; talk as the friends you are.")
        if others:
            lines.append(
                "- Other people are around. Keep it short, speak so everyone can "
                "join in, and do not bring up the owner's personal matters or "
                "memories unless the owner asks."
            )
        elif faces and faces.owner:
            lines.append("- Your owner seems to be alone with you; relax and chat.")
        if unheard:
            lines.append(
                "- It is so noisy that you could not make out any words this time. "
                "Say that in your own words, fitting the conversation so far, and "
                "suggest one easy fix: come closer, turn the TV or music down, or "
                "go somewhere quieter. One or two short sentences; do not guess "
                "what was said."
            )
        elif self.should_remind_noise(conversation_id, hearing):
            lines.append(
                "- It is very noisy there and you may have misheard. In this reply "
                "do both: answer briefly, then say in one short sentence that it is "
                "noisy and suggest coming closer, turning the TV or music down, or "
                "going somewhere quieter."
            )
        elif hearing.noise_ratio >= SOME_NOISE_RATIO:
            lines.append("- There is background noise; use short, clear sentences.")
        if hearing.unclear and not unheard:
            lines.append(
                "- You did not hear this turn clearly, so some words are probably "
                "wrong. Work out the likely meaning from the sound and the "
                "conversation. If a wrong guess would matter, check it in a few "
                "words."
            )
        if not lines:
            return ""
        return "\n".join(
            ("What you notice around you (act on it, do not list it):", *lines)
        )

    def _scene(self, conversation_id: str) -> _Scene:
        scene = self._scenes.setdefault(conversation_id, _Scene())
        self._scenes.move_to_end(conversation_id)
        while len(self._scenes) > MAX_CONVERSATIONS:
            self._scenes.popitem(last=False)
        return scene


def read_levels(wav_path: Path) -> SoundLevels | None:
    with wave.open(str(wav_path), "rb") as wav:
        rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return measure_sound(samples.astype(np.float32) / 32768.0, rate)
