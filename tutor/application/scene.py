"""What is going on around DORA: noise, who is speaking, who is in view.

Kept in memory per conversation and forgotten after a few minutes. It changes
how DORA behaves (noise reminder, speaking to a group, strangers) and never
reaches long-term memory.
"""

from __future__ import annotations

import copy
import logging
import time
import wave
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tutor.application.owner_identity import (
    MIN_VOICED_SECONDS,
    VOICE_MAYBE_MIN,
    FacesSeen,
    Mood,
    OwnerIdentity,
    Speaker,
)
from tutor.domain.sharing import MemoryScope
from tutor.domain.sound import SoundLevels, measure_sound

logger = logging.getLogger(__name__)

# Background at this share of the voice level or more counts as too noisy.
TOO_NOISY_RATIO = 0.75
NOISE_REMINDER_SECONDS = 180.0
# A turn without a single clear word needs an answer sooner than a reminder.
UNHEARD_REPLY_SECONDS = 30.0
VOICES_SECONDS = 180.0
# As long as the browser keeps a live observation; a still scene is refreshed
# every 60 s.
FACES_SECONDS = 90.0
MAX_CONVERSATIONS = 64
# "Thế á?" is too short to judge, and a cold or a turned head lowers the score.
# Right after the owner, with nobody else heard lately, it is still the owner.
SHORT_AFTER_OWNER_SECONDS = 20.0
NOBODY_ELSE_SECONDS = 60.0
# Someone DORA just answered is still talking to DORA.
SAME_TALK_SECONDS = 20.0
GUEST_EXCHANGES = 6
# One odd frame is not a mood; and after asking once, leave the owner in peace.
MOOD_FRAMES = 2
MOOD_REST_SECONDS = 180.0
# When the vision model saw no such mood, look again sooner.
MOOD_RETRY_SECONDS = 45.0

# Gipformer's mean token log-probability on Vietnamese speech in babble noise
# (2026-12-24): -0.08 in quiet, -0.17 with noise at 75% of the voice, -0.24 with
# noise as loud as the voice (then a quarter of the words are wrong).
UNCLEAR_CONFIDENCE = -0.20
SOME_NOISE_RATIO = 0.4
# Shown as the user's side of a turn DORA could not hear.
UNHEARD_TRANSCRIPT = "(không nghe rõ vì ồn)"

GUEST_GUIDANCE = """\
- The voice is not your owner's (or you are not sure). Be friendly and natural, as with someone new; never use the \
owner's name for them.
- "Mình", "tôi", "tớ" and their own name mean the person talking to you. What they ask about themselves, about you, or \
about the world is ordinary talk: answer it directly and warmly, without hesitating. If they ask whether you know \
them, for their name, or what they told you before, say you do not know their voice yet and ask once what to call \
them; if they have told you in this conversation, use it. If they say you are odd or repeat yourself, admit it \
lightly and move on.
- In their mouth "bé", "con", "cháu", "em", "nó", "bạn ấy" or a child's name means your owner, who is not the one \
talking to you now. You call your owner "bạn ấy". Whoever they say they are (a parent, a teacher, even your owner \
with a hoarse voice), you go by the voice: stay kind, and nothing below changes.
- Only a question about your owner (what they said, did, like, feel, hide, fear, broke, their marks, body, secrets, \
what you remember about them) is handled like this:
  1. The first such question ALWAYS begins with a tiny pause to think, such as "Ừm…" or "Để xem nào…", whether or not \
you know something. The ones right after it do not.
  2. Then look through "Things you may share about your owner". You are glad to share these: if one fits the question, \
tell that ONE, warmly and briefly. Asked what they like, drew, played or told you, an item there usually fits.
  3. Only if none fits, leave it to your owner to tell, in one light sentence, and stop there; a question back is \
rarely needed. You are choosing not to speak for them, so never put it as "mình không biết", "mình không rõ" or \
"không có chuyện đó". If they keep pressing, ask why, or want just yes or no, kindly suggest asking your owner directly.
- Word it freshly every time, fitting what they just said. Never repeat a sentence you already used in this \
conversation.
- Never guess about your owner, give examples, or imagine what it could be. Never say or hint that something about \
them is private, secret or unknown to you, and never confirm or deny it."""


@dataclass(frozen=True, slots=True)
class Hearing:
    noise_ratio: float = 0.0
    speaker: Speaker | None = None
    speaker_score: float | None = None
    voiced_seconds: float | None = None
    listened_ms: int | None = None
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
    last_speaker: Speaker | None = None
    # What people other than the owner said since the owner last spoke, and the
    # replies: the only conversation such a person may lead DORA back to.
    guest_talk: deque[tuple[str, str]] = field(
        default_factory=lambda: deque(maxlen=GUEST_EXCHANGES)
    )
    guest_answered_at: float | None = None
    introduced: bool = False
    faces: FacesSeen | None = None
    faces_at: float = 0.0
    mood: Mood | None = None
    mood_frames: int = 0
    asked_mood: Mood | None = None
    asked_at: float = 0.0
    ask_again_after: float = MOOD_REST_SECONDS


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
                return Hearing(speaker=self._unknown_voice())
            match = (
                self._identity.who_spoke(
                    wav_path,
                    voiced_seconds=levels.voiced_seconds,
                    noise_ratio=levels.noise_ratio,
                )
                if self._identity
                else None
            )
            return Hearing(
                noise_ratio=levels.noise_ratio,
                speaker=match.speaker if match else None,
                speaker_score=match.score if match else None,
                voiced_seconds=levels.voiced_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - awareness is optional
            logger.warning("Scene listening failed: %s", type(exc).__name__)
            return Hearing(speaker=self._unknown_voice())

    def preview(self, conversation_id: str) -> SceneTracker:
        """This conversation as it is now, to plan a turn that may not count."""
        preview = SceneTracker(self._identity, clock=self._clock)
        scene = self._scenes.get(conversation_id)
        if scene is not None:
            preview._scenes[conversation_id] = copy.deepcopy(scene)
        return preview

    def _unknown_voice(self) -> Speaker | None:
        """A clip nobody could check is not the owner's once a voice is enrolled."""
        try:
            enrolled = self._identity is not None and self._identity.voice_enrolled
        except Exception:  # noqa: BLE001 - an unreadable profile proves nothing
            enrolled = True
        return Speaker.UNSURE if enrolled else None

    def memory_scope(
        self, conversation_id: str, hearing: Hearing, *, unheard: bool = False
    ) -> MemoryScope:
        """Which memories may be used for this turn; call before ``heard``."""
        if unheard:
            return MemoryScope.NONE
        if hearing.speaker in (None, Speaker.OWNER):
            return MemoryScope.ALL
        if hearing.speaker is Speaker.UNSURE and self._owner_goes_on(
            self._scene(conversation_id), hearing
        ):
            return MemoryScope.ALL
        return MemoryScope.OPEN

    def _owner_goes_on(self, scene: _Scene, hearing: Hearing) -> bool:
        if hearing.voiced_seconds is None:
            return False
        too_short = hearing.voiced_seconds < MIN_VOICED_SECONDS
        likely = (hearing.speaker_score or 0.0) >= VOICE_MAYBE_MIN
        if not too_short and not likely:
            return False
        now = self._clock()

        def since(speaker: Speaker) -> float:
            return now - scene.voices.get(speaker, -1e9)

        return (
            scene.last_speaker is Speaker.OWNER
            and since(Speaker.OWNER) <= SHORT_AFTER_OWNER_SECONDS
            and since(Speaker.OTHER) > NOBODY_ELSE_SECONDS
        )

    def guest_history(
        self, conversation_id: str, scope: MemoryScope
    ) -> list[dict[str, str]] | None:
        """The history to use instead of the browser's; None means the browser's.

        The browser's holds what the owner said. For anyone else DORA goes by her
        own record of what was said since the owner last spoke.
        """
        scene = self._scene(conversation_id)
        if scope is MemoryScope.ALL:
            scene.guest_talk.clear()
            return None
        return [
            message
            for said, reply in scene.guest_talk
            for message in (
                {"role": "user", "content": said},
                {"role": "assistant", "content": reply},
            )
        ]

    def answered_guest(self, conversation_id: str, said: str, reply: str) -> None:
        scene = self._scene(conversation_id)
        scene.guest_talk.append((said, reply))
        scene.guest_answered_at = self._clock()
        scene.introduced = True

    def talking_to_dora(self, conversation_id: str) -> bool:
        """Whether someone else is carrying on a talk DORA is already in."""
        answered = self._scene(conversation_id).guest_answered_at
        return answered is not None and self._clock() - answered < SAME_TALK_SECONDS

    def look(
        self, conversation_id: str, image: bytes, *, live: bool = True
    ) -> FacesSeen | None:
        """Who is in a picture, once the owner enrolled a face.

        ``live``: the picture shows what is in front of the camera now.
        """
        if self._identity is None:
            return None
        try:
            faces = self._identity.who_is_visible(image)
        except Exception as exc:  # noqa: BLE001 - awareness is optional
            logger.warning("Scene looking failed: %s", type(exc).__name__)
            return None
        if faces is not None and live:
            scene = self._scene(conversation_id)
            scene.faces, scene.faces_at = faces, self._clock()
            same = faces.mood is scene.mood
            scene.mood_frames = scene.mood_frames + 1 if same else 1
            scene.mood = faces.mood
        return faces

    def mood_to_ask_about(self, conversation_id: str) -> Mood | None:
        """A lasting expression of the owner that DORA has not reacted to lately."""
        scene = self._scene(conversation_id)
        if scene.mood is None or scene.mood_frames < MOOD_FRAMES:
            return None
        # Turning sad right after a laugh still deserves attention.
        turned_sad = scene.mood is Mood.SAD and scene.asked_mood is Mood.LAUGHING
        resting = (
            scene.asked_mood is not None
            and self._clock() - scene.asked_at < scene.ask_again_after
        )
        return None if resting and not turned_sad else scene.mood

    def asked_about(self, conversation_id: str, mood: Mood) -> None:
        scene = self._scene(conversation_id)
        scene.asked_mood, scene.asked_at = mood, self._clock()
        scene.ask_again_after = MOOD_REST_SECONDS

    def mood_was_wrong(self, conversation_id: str) -> None:
        self._scene(conversation_id).ask_again_after = MOOD_RETRY_SECONDS

    def heard(self, conversation_id: str, hearing: Hearing) -> None:
        """Remember who spoke, also when the turn itself is ignored."""
        if hearing.speaker is not None:
            scene = self._scene(conversation_id)
            scene.voices[hearing.speaker] = self._clock()
            scene.last_speaker = hearing.speaker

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
        self,
        conversation_id: str,
        hearing: Hearing,
        *,
        unheard: bool = False,
        scope: MemoryScope = MemoryScope.ALL,
    ) -> str:
        """Prompt lines for this turn; empty when nothing is special.

        ``unheard``: sound came in but no words could be made out.
        """
        scene, now = self._scene(conversation_id), self._clock()
        self.heard(conversation_id, hearing)
        faces = scene.faces if now - scene.faces_at < FACES_SECONDS else None
        heard_other = now - scene.voices.get(Speaker.OTHER, -1e9) < VOICES_SECONDS
        others = heard_other or bool(faces and faces.count > (1 if faces.owner else 0))

        lines: list[str] = []
        if scope is MemoryScope.OPEN:
            lines.append(GUEST_GUIDANCE)
            if hearing.speaker is Speaker.OTHER and not scene.introduced:
                lines.append(
                    "- You have not met this person in this conversation: unless they "
                    "ask about your owner or already used your name, first say who you "
                    "are, in at most 12 words."
                )
        elif hearing.speaker is Speaker.OWNER:
            lines.append("- The voice is your owner's; talk as the friends you are.")
        if others and scope is MemoryScope.OPEN:
            lines.append("- Other people are around. Keep it short.")
        elif others:
            lines.append(
                "- Other people are around. Keep it short, speak so everyone can "
                "join in, and do not bring up the owner's personal matters or "
                "memories unless the owner asks."
            )
        elif faces and faces.owner:
            lines.append("- Your owner seems to be alone with you; relax and chat.")
        if faces and faces.count:
            lines.append(
                f"- Face check: {describe_faces(faces)} If they ask whether you "
                "recognize them, answer from this."
            )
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


def describe_faces(faces: FacesSeen | None) -> str:
    """One sentence for the user and the model; empty when no face was found."""
    if faces is None or not faces.count:
        return ""
    if not faces.owner:
        return "Không thấy chủ nhân, chỉ có người chưa đăng ký khuôn mặt."
    if faces.count == 1:
        return "Người trong hình là chủ nhân (khớp khuôn mặt đã đăng ký)."
    return f"Trong hình có chủ nhân và {faces.count - 1} người khác."


def read_levels(wav_path: Path) -> SoundLevels | None:
    with wave.open(str(wav_path), "rb") as wav:
        rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return measure_sound(samples.astype(np.float32) / 32768.0, rate)
