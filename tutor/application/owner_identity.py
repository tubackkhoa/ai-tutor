"""Enroll the owner's voice and face, then say who a clip or picture shows."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

from tutor.ports.identity import (
    Embedding,
    FaceEmbedder,
    OwnerProfile,
    OwnerProfileRepository,
    VoiceEmbedder,
)

# Cosine to the average owner voice with ReDimNet2-B3, measured on 133 Vietnamese
# speakers of Common Voice with 5 enrolled clips (2026-12-26). At 0.40 0.3% of
# other people pass, and 9% of the owner's clips fail (17% of 1.2 s clips, 13%
# with voices behind them); 106 of the speakers never failed.
VOICE_OWNER_MIN = 0.40
# Music or noise lowers the owner's score but not other people's, so less is
# enough there. Measured with 40 songs behind 133 speakers (2026-12-26): over
# music 5-10 dB quieter than the voice 96% of the owner's clips pass at 0.30
# (86-89% at 0.40), and 1.3-1.6% of other people's.
SOME_NOISE_OWNER_MIN = 0.35
NOISY_OWNER_MIN = 0.30
# From here it may well be the owner: 5% of the owner's clips are below, 2% of
# other people's are above. Enough only right after the owner spoke.
VOICE_MAYBE_MIN = 0.30
CLEAR_VOICED_SECONDS = 1.2
CLEAR_NOISE_RATIO = 0.2
# In a short or slightly noisy clip only a low score rules the owner out.
UNCLEAR_VOICE_OTHER_MAX = 0.25
# A new sample this far from the others is not the same person: it kept 97% of
# the right samples and none of 660 comparisons with somebody else.
VOICE_SAMPLE_MIN = 0.40
# Noise pulls every score down.
NOISY_RATIO = 0.4
NOISY_VOICE_OTHER_MAX = 0.15
MIN_ENROLL_SECONDS = 1.2
# "Mình là ai?" is this short. Such a clip can show the owner but never rules the
# owner out. Loudest 0.4-0.85 s of 2,116 clips, 134 speakers (2026-12-26): at 0.35
# 83% of the owner's clips of 0.4-0.6 s pass and 93% of 0.6-0.8 s, 0.3-0.5% of
# other people's.
MIN_VOICED_SECONDS = 0.8
SHORT_OWNER_MIN = 0.35
# Below this nothing is judged, unless noise hides how long someone spoke.
MIN_SCORED_SECONDS = 0.2
# Published SFace threshold for "same person".
FACE_OWNER_MIN = 0.363
MAX_SAMPLES = 5
# Checked on 480 labelled faces (2026-12-24): happy 0.80 found 93% of the happy
# faces but also 30% of the neutral ones; sad 0.60 found 47% and 2%. So this is
# only a first filter; the vision model confirms before DORA says anything.
HAPPY_MIN = 0.85
SAD_MIN = 0.60


class Speaker(str, Enum):
    OWNER = "owner"
    OTHER = "other"
    UNSURE = "unsure"


@dataclass(frozen=True, slots=True)
class VoiceMatch:
    speaker: Speaker
    # Likeness to the owner's voice; None when the clip was too short to judge.
    score: float | None = None


class Mood(str, Enum):
    """The owner's expressions that DORA may ask about without being spoken to."""

    LAUGHING = "laughing"
    SAD = "sad"


@dataclass(frozen=True, slots=True)
class FacesSeen:
    count: int
    owner: bool
    mood: Mood | None = None


@dataclass(frozen=True, slots=True)
class LoginFace:
    count: int
    owner: bool
    # See FaceReading.turn; of the largest face.
    turn: float = 0.0


class OwnerIdentity:
    def __init__(
        self,
        repository: OwnerProfileRepository,
        voices: VoiceEmbedder,
        faces: FaceEmbedder,
    ) -> None:
        self._repository = repository
        self._voices = voices
        self._faces = faces
        self._lock = threading.Lock()
        self._profile: OwnerProfile | None = None

    @property
    def profile(self) -> OwnerProfile:
        if self._profile is None:
            self._profile = self._repository.load()
        return self._profile

    def enroll_voice(self, wav_path: Path, voiced_seconds: float) -> int:
        """Add one clip of the owner; returns how many are stored."""
        if voiced_seconds < MIN_ENROLL_SECONDS:
            raise ValueError("Câu nói hơi ngắn. Bạn nói một câu dài hơn nhé.")
        embedding = self._voices.embed(wav_path)
        with self._lock:
            known = () if self.voice_outdated else self.profile.voices
            if known and _cosine(_mean(known), embedding) < VOICE_SAMPLE_MIN:
                raise ValueError(
                    "Giọng này khác các mẫu trước. Hãy để một người nói ở chỗ yên "
                    "tĩnh, hoặc xóa mẫu cũ rồi đăng ký lại."
                )
            return len(
                self._save(
                    replace(
                        self.profile,
                        voices=(*known, embedding)[-MAX_SAMPLES:],
                        voice_model=self._voices.model_id,
                    )
                ).voices
            )

    def enroll_face(self, image: bytes) -> int:
        faces = [face.embedding for face in self._faces.read_faces(image)]
        if len(faces) != 1:
            raise ValueError(
                "Chưa thấy khuôn mặt nào. Bạn lại gần và nhìn thẳng vào camera nhé."
                if not faces
                else "Có nhiều khuôn mặt. Chỉ để chủ nhân trước camera nhé."
            )
        with self._lock:
            known = self.profile.faces
            if known and _best(known, faces[0]) < FACE_OWNER_MIN:
                raise ValueError(
                    "Khuôn mặt này khác mẫu trước. Hãy xóa mẫu cũ rồi đăng ký lại."
                )
            return len(
                self._save(
                    replace(self.profile, faces=(*known, faces[0])[-MAX_SAMPLES:])
                ).faces
            )

    def forget(self) -> None:
        with self._lock:
            self._repository.delete()
            self._profile = OwnerProfile()

    @property
    def voice_enrolled(self) -> bool:
        return bool(self.profile.voices)

    @property
    def face_enrolled(self) -> bool:
        return bool(self.profile.faces)

    @property
    def voice_outdated(self) -> bool:
        """Samples of an earlier model prove nothing; the owner must record again."""
        profile = self.profile
        return bool(profile.voices) and profile.voice_model != self._voices.model_id

    def who_spoke(
        self, wav_path: Path, *, voiced_seconds: float, noise_ratio: float
    ) -> VoiceMatch | None:
        """None until a voice is enrolled; the clip is then not analyzed at all."""
        known = self.profile.voices
        if not known:
            return None
        # Over music few moments stand out, however long someone spoke.
        too_short = voiced_seconds < MIN_VOICED_SECONDS
        if self.voice_outdated or (
            voiced_seconds < MIN_SCORED_SECONDS and noise_ratio < NOISY_RATIO
        ):
            return VoiceMatch(Speaker.UNSURE)
        score = _cosine(_mean(known), self._voices.embed(wav_path))
        if noise_ratio >= NOISY_RATIO:
            owner_min = NOISY_OWNER_MIN
        elif noise_ratio >= CLEAR_NOISE_RATIO:
            owner_min = SOME_NOISE_OWNER_MIN
        elif too_short:
            owner_min = SHORT_OWNER_MIN
        else:
            owner_min = VOICE_OWNER_MIN
        if score >= owner_min:
            return VoiceMatch(Speaker.OWNER, score)
        if too_short:
            return VoiceMatch(Speaker.UNSURE, score)
        if noise_ratio >= NOISY_RATIO:
            other_max = NOISY_VOICE_OTHER_MAX
        elif voiced_seconds < CLEAR_VOICED_SECONDS or noise_ratio >= CLEAR_NOISE_RATIO:
            other_max = UNCLEAR_VOICE_OTHER_MAX
        else:
            other_max = VOICE_MAYBE_MIN
        speaker = Speaker.OTHER if score < other_max else Speaker.UNSURE
        return VoiceMatch(speaker, score)

    def who_is_visible(self, image: bytes) -> FacesSeen | None:
        """None until a face is enrolled; pictures are then not analyzed at all."""
        known = self.profile.faces
        if not known:
            return None
        faces = self._faces.read_faces(image)
        owner = max(faces, key=lambda face: _best(known, face.embedding), default=None)
        if owner is None or _best(known, owner.embedding) < FACE_OWNER_MIN:
            return FacesSeen(count=len(faces), owner=False)
        return FacesSeen(count=len(faces), owner=True, mood=_mood(owner.expressions))

    def face_at_login(self, image: bytes) -> LoginFace:
        """Judges only a face that is alone in the picture."""
        known = self.profile.faces
        faces = self._faces.read_faces(image) if known else ()
        if len(faces) != 1:
            return LoginFace(count=len(faces), owner=False)
        return LoginFace(
            count=1,
            owner=_best(known, faces[0].embedding) >= FACE_OWNER_MIN,
            turn=faces[0].turn,
        )

    def _save(self, profile: OwnerProfile) -> OwnerProfile:
        self._repository.save(profile)
        self._profile = profile
        return profile


def _mood(expressions: Mapping[str, float]) -> Mood | None:
    if expressions.get("happy", 0.0) >= HAPPY_MIN:
        return Mood.LAUGHING
    if expressions.get("sad", 0.0) >= SAD_MIN:
        return Mood.SAD
    return None


def _unit(vector: Embedding) -> Embedding:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return tuple(value / norm for value in vector)


def _mean(vectors: tuple[Embedding, ...]) -> Embedding:
    units = [_unit(vector) for vector in vectors]
    return tuple(sum(column) / len(units) for column in zip(*units, strict=True))


def _cosine(left: Embedding, right: Embedding) -> float:
    return sum(a * b for a, b in zip(_unit(left), _unit(right), strict=True))


def _best(known: tuple[Embedding, ...], face: Embedding) -> float:
    return max(_cosine(sample, face) for sample in known)
