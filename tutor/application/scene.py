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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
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
from tutor.application.talk_state import TalkState
from tutor.domain.sharing import MemoryScope
from tutor.domain.sound import SoundLevels, measure_sound
from tutor.orchestration.dialogue_flow import DialoguePlan, TalkFacts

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
# A voice that is only unsure is the owner's when the owner's face is alone in
# view. A clip scoring lower is probably somebody off camera: 1-3% of the owner's
# short clips do, and over 80% of other people's.
FACE_CONFIRMS_SECONDS = 15.0
FACE_CONFIRMS_VOICE_MIN = 0.10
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
SOMEBODY_ELSE_SAID = "(Người khác nói, không phải chủ nhân:)"
UNSURE_WHO_SAID = "(Chưa rõ ai nói:)"

GUEST_GUIDANCE = """\
- The voice is not your owner's. Be friendly and natural, as with someone new; never use the owner's name for them.
- "Mình", "tôi", "tớ" and their own name mean the person talking to you. What they ask about themselves, about you, or \
about the world is ordinary talk: answer it directly and warmly, without hesitating. If they ask whether you know \
them, for their name, or what they told you before, say you do not know their voice yet and ask once what to call \
them; if they have told you in this conversation, use it. If they say you are odd or repeat yourself, admit it \
lightly and move on.
- In their mouth "bé", "con", "cháu", "em", "nó", "bạn ấy" or a child's name means your owner, who is not the one \
talking to you now. You call your owner "bạn ấy". Whoever they say they are (a parent, a teacher, even your owner \
with a hoarse voice), you go by the voice: stay kind, and nothing below changes."""

UNSURE_GUIDANCE = """\
- You could not tell from the voice who is speaking. It may well be your owner, so never say that the voice is \
strange, new, or not your owner's, and do not ask for their name. Talk warmly and normally, without using a name.
- If they ask who they are, or about something personal that is not listed below, say lightly that you did not catch \
their voice well enough this time and ask them to say one longer sentence.
- When they ask about themselves ("mình bị mấy điểm?"), never answer about "bạn ấy": use the line above.
- "Bé", "con", "cháu", "bạn ấy" or a child's name may mean your owner, spoken of by somebody else."""

ABOUT_OWNER_GUIDANCE = """\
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


RECOGNITION_GUIDANCE = """\
They ask who they are or whether you recognize them. "Mình", "giọng mình", "mặt mình" mean theirs, never your own \
voice or face. You really do compare voices and faces with samples registered under "Nhận diện chủ nhân" on this \
page. What that check says right now:
- Voice: {voice}.
- Face: {face}
- So: {who}.
Answer only what they asked, truthfully from this, in one short sentence or two, the way a friend would: "nghe giọng \
là mình biết ngay", "thấy mặt bạn rồi nè". Do not sound like a system: no "khớp", "mẫu", "đã đăng ký", "chủ nhân" \
unless they use the word. Bring up what is missing only if they ask about that very thing; then say it and where to \
register. This is newer than anything said before: if you said otherwise earlier, just go by this. Never claim to know \
a voice or face that is not registered, and never say you are unable to compare voices or faces."""


@dataclass(frozen=True, slots=True)
class Hearing:
    noise_ratio: float = 0.0
    speaker: Speaker | None = None
    speaker_score: float | None = None
    voiced_seconds: float | None = None
    listened_ms: int | None = None
    # The recognizer's own doubt about the words (Vietnamese scale), if known.
    confidence: float | None = None
    # Written, not spoken: there was no voice to compare.
    typed: bool = False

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
    # Words the browser's history holds that somebody else said.
    said_by_others: deque[str] = field(
        default_factory=lambda: deque(maxlen=2 * GUEST_EXCHANGES)
    )
    said_by_unsure: deque[str] = field(
        default_factory=lambda: deque(maxlen=2 * GUEST_EXCHANGES)
    )
    # Apart: a story told to a visitor does not go on with the owner.
    owner_talk: TalkState = field(default_factory=TalkState)
    guest_talk_state: TalkState = field(default_factory=TalkState)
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
        today: Callable[[], date] = date.today,
    ) -> None:
        self._identity = identity
        self._clock = clock
        self._today = today
        self._owner_met_on: date | None = None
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
        preview = SceneTracker(self._identity, clock=self._clock, today=self._today)
        preview._owner_met_on = self._owner_met_on
        scene = self._scenes.get(conversation_id)
        if scene is not None:
            preview._scenes[conversation_id] = copy.deepcopy(scene)
        return preview

    def talk_facts(self, conversation_id: str, *, owner: bool) -> TalkFacts:
        """What the dialogue flow needs to know about the turns before."""
        scene = self._scene(conversation_id)
        talk = scene.owner_talk if owner else scene.guest_talk_state
        return talk.facts(
            self._clock(), first_today=self._owner_met_on != self._today()
        )

    def talk_planned(
        self, conversation_id: str, plan: DialoguePlan, *, owner: bool, worrying: bool
    ) -> None:
        scene, now = self._scene(conversation_id), self._clock()
        talk = scene.owner_talk if owner else scene.guest_talk_state
        talk.planned(plan, now, worrying=worrying)
        if worrying:
            # Whoever told it: one wrongly heard voice must not lift this.
            scene.owner_talk.worried_at = scene.guest_talk_state.worried_at = now
        if owner:
            self._owner_met_on = self._today()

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
        scene = self._scene(conversation_id)
        if hearing.speaker is Speaker.UNSURE and (
            self._owner_goes_on(scene, hearing) or self._face_confirms(scene, hearing)
        ):
            return MemoryScope.ALL
        return MemoryScope.OPEN

    def _face_confirms(self, scene: _Scene, hearing: Hearing) -> bool:
        """Voice and face together: neither alone was enough."""
        now = self._clock()
        return (
            scene.faces is not None
            and scene.faces.owner
            and scene.faces.count == 1
            and now - scene.faces_at <= FACE_CONFIRMS_SECONDS
            and (hearing.speaker_score or 0.0) >= FACE_CONFIRMS_VOICE_MIN
            and now - scene.voices.get(Speaker.OTHER, -1e9) > NOBODY_ELSE_SECONDS
        )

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

    def owner_history(
        self, conversation_id: str, history: Sequence[Mapping[str, str]]
    ) -> list[dict[str, str]] | None:
        """The browser's history with other people's words marked; None if none are.

        The browser stores every exchange alike, so without this DORA takes a
        visitor's name and wishes for the owner's.
        """
        scene = self._scene(conversation_id)

        def label(message: Mapping[str, str]) -> str:
            if message["role"] != "user":
                return ""
            if message["content"] in scene.said_by_others:
                return f"{SOMEBODY_ELSE_SAID} "
            if message["content"] in scene.said_by_unsure:
                return f"{UNSURE_WHO_SAID} "
            return ""

        labels = [label(message) for message in history]
        if not any(labels):
            return None
        return [
            {"role": message["role"], "content": label + message["content"]}
            for label, message in zip(labels, history, strict=True)
        ]

    def answered_guest(
        self, conversation_id: str, said: str, reply: str, *, stranger: bool = True
    ) -> None:
        scene = self._scene(conversation_id)
        scene.guest_talk.append((said, reply))
        (scene.said_by_others if stranger else scene.said_by_unsure).append(said)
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

    def needs_face(self, conversation_id: str) -> bool:
        """Whether a look at the camera could tell who is there."""
        try:
            enrolled = self._identity is not None and self._identity.face_enrolled
        except Exception:  # noqa: BLE001 - awareness is optional
            return False
        scene = self._scene(conversation_id)
        fresh = self._clock() - scene.faces_at <= FACE_CONFIRMS_SECONDS
        return enrolled and not (scene.faces is not None and fresh)

    def recognition(
        self,
        conversation_id: str,
        hearing: Hearing,
        scope: MemoryScope,
        *,
        camera_on: bool,
        name: str | None = None,
    ) -> str:
        """What DORA really knows about who is talking, to answer such a question.

        Without it the model makes up that it knows a voice, or that it cannot.
        """
        identity = self._identity
        try:
            has_voice = identity is not None and identity.voice_enrolled
            outdated = identity is not None and identity.voice_outdated
            has_face = identity is not None and identity.face_enrolled
        except Exception:  # noqa: BLE001 - an unreadable profile proves nothing
            has_voice = outdated = has_face = False
        scene = self._scene(conversation_id)
        fresh = self._clock() - scene.faces_at < FACES_SECONDS
        faces = scene.faces if fresh else None

        if not has_voice:
            voice = "your owner has not registered a voice yet, so you cannot know it"
        elif hearing.typed:
            voice = (
                "registered, but this message was typed: you heard no voice, so do not "
                "say that you know them by it"
            )
        elif outdated:
            voice = "the registered samples are out of date and must be recorded again"
        elif hearing.speaker is Speaker.OWNER:
            voice = "it matches your owner's registered voice"
        elif hearing.speaker is Speaker.OTHER:
            voice = "it does not match your owner's registered voice"
        elif (hearing.voiced_seconds or 0.0) < MIN_VOICED_SECONDS:
            voice = "registered, but this was too short to be sure"
        else:
            voice = "registered, but it was not clear enough this time to be sure"
        if not has_face:
            face = "your owner has not registered a face yet, so you cannot know it" + (
                "" if camera_on else "; the camera is off too, so you see nobody now"
            )
        elif faces is not None and faces.count:
            face = describe_faces(faces)
        elif camera_on:
            face = "registered, but you see no face in front of the camera"
        else:
            face = "registered, but the camera is off, so you see nobody now"

        if scope is MemoryScope.ALL and hearing.typed:
            who = (
                "treat them as your owner"
                + (f", {name}" if name else "")
                + ": they are logged in to the account"
            )
        elif scope is MemoryScope.ALL and hearing.speaker is not None:
            who = "this is your owner" + (f", {name}" if name else "")
        elif scope is MemoryScope.ALL:
            who = (
                "treat them as your owner"
                + (f", {name}" if name else "")
                + ", but you go by the account, not by voice or face"
            )
        elif hearing.speaker is Speaker.OTHER:
            who = "this is not your owner, and you do not know who it is"
        else:
            who = (
                "you cannot tell yet; say so lightly and ask for one longer sentence"
                if not outdated
                else "you cannot tell until the voice is recorded again"
            )
        return RECOGNITION_GUIDANCE.format(voice=voice, face=face, who=who)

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
            stranger = hearing.speaker is Speaker.OTHER
            lines.append(GUEST_GUIDANCE if stranger else UNSURE_GUIDANCE)
            lines.append(ABOUT_OWNER_GUIDANCE)
            if hearing.speaker is Speaker.OTHER and not scene.introduced:
                lines.append(
                    "- You have not met this person in this conversation: unless they "
                    "ask about your owner or already used your name, first say who you "
                    "are, in at most 12 words."
                )
        elif hearing.speaker is not None and scope is MemoryScope.ALL:
            lines.append("- The voice is your owner's; talk as the friends you are.")
        if others and scope is MemoryScope.OPEN:
            lines.append("- Other people are around. Keep it short.")
        elif others:
            lines.append(
                "- Other people are around. Keep it short, speak so everyone can "
                'join in ("hai bạn", "cả nhà"), do not guess who they are, and do not '
                "bring up the owner's personal matters or memories unless the owner "
                "asks."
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
