"""Recognizing the companion's owner by voice and face.

Only numeric embeddings cross these ports and reach storage; recordings and
pictures are used in memory and dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

Embedding = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class OwnerProfile:
    voices: tuple[Embedding, ...] = ()
    faces: tuple[Embedding, ...] = ()
    # The model that made ``voices``; other models cannot read them.
    voice_model: str = ""


@dataclass(frozen=True, slots=True)
class FaceReading:
    embedding: Embedding
    # Probability of each basic expression ("happy", "sad", ...), if known.
    expressions: Mapping[str, float] = field(default_factory=dict)
    # Nose position between the eyes, in distances between the eyes: 0 facing the
    # camera, positive with the head turned to its own left (unmirrored picture).
    turn: float = 0.0


class VoiceEmbedder(Protocol):
    model_id: str

    def embed(self, wav_path: Path) -> Embedding: ...


class FaceEmbedder(Protocol):
    def read_faces(self, image: bytes) -> Sequence[FaceReading]:
        """One reading per face in the picture, largest face first."""
        ...


class OwnerProfileRepository(Protocol):
    def load(self) -> OwnerProfile: ...

    def save(self, profile: OwnerProfile) -> None: ...

    def delete(self) -> None: ...
