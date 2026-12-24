"""Enroll the owner's voice and face, then say who a clip or picture shows."""

from __future__ import annotations

import math
import threading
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

# Cosine to the average owner voice, measured on 22 speakers (2026-12-24): the
# same speaker scored 0.68 or more in 95% of clips of 1.5 s and longer, another
# speaker below 0.50 in 95%. In between DORA does not claim to know.
VOICE_OWNER_MIN = 0.60
VOICE_OTHER_MAX = 0.40
# Noise pulls every score down (same speaker: 5% of clips fell under 0.46).
NOISY_RATIO = 0.4
NOISY_VOICE_OTHER_MAX = 0.25
MIN_ENROLL_SECONDS = 1.2
# Below this a voice cannot be judged.
MIN_VOICED_SECONDS = 0.8
# Published SFace threshold for "same person".
FACE_OWNER_MIN = 0.363
MAX_SAMPLES = 5


class Speaker(str, Enum):
    OWNER = "owner"
    OTHER = "other"
    UNSURE = "unsure"


@dataclass(frozen=True, slots=True)
class FacesSeen:
    count: int
    owner: bool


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
            known = self.profile.voices
            if known and _cosine(_mean(known), embedding) < VOICE_OTHER_MAX:
                raise ValueError(
                    "Giọng này khác các mẫu trước. Hãy để một người nói ở chỗ yên "
                    "tĩnh, hoặc xóa mẫu cũ rồi đăng ký lại."
                )
            return len(
                self._save(
                    replace(self.profile, voices=(*known, embedding)[-MAX_SAMPLES:])
                ).voices
            )

    def enroll_face(self, image: bytes) -> int:
        faces = self._faces.embed_faces(image)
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

    def who_spoke(
        self, wav_path: Path, *, voiced_seconds: float, noise_ratio: float
    ) -> Speaker | None:
        """None until a voice is enrolled; the clip is then not analyzed at all."""
        known = self.profile.voices
        if not known:
            return None
        if voiced_seconds < MIN_VOICED_SECONDS:
            return Speaker.UNSURE
        score = _cosine(_mean(known), self._voices.embed(wav_path))
        if score >= VOICE_OWNER_MIN:
            return Speaker.OWNER
        noisy = noise_ratio >= NOISY_RATIO
        if score < (NOISY_VOICE_OTHER_MAX if noisy else VOICE_OTHER_MAX):
            return Speaker.OTHER
        return Speaker.UNSURE

    def who_is_visible(self, image: bytes) -> FacesSeen | None:
        """None until a face is enrolled; pictures are then not analyzed at all."""
        known = self.profile.faces
        if not known:
            return None
        faces = self._faces.embed_faces(image)
        return FacesSeen(
            count=len(faces),
            owner=any(_best(known, face) >= FACE_OWNER_MIN for face in faces),
        )

    def _save(self, profile: OwnerProfile) -> OwnerProfile:
        self._repository.save(profile)
        self._profile = profile
        return profile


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
