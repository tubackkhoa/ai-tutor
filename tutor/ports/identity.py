"""Recognizing the companion's owner by voice and face.

Only numeric embeddings cross these ports and reach storage; recordings and
pictures are used in memory and dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

Embedding = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class OwnerProfile:
    voices: tuple[Embedding, ...] = ()
    faces: tuple[Embedding, ...] = ()


class VoiceEmbedder(Protocol):
    def embed(self, wav_path: Path) -> Embedding: ...


class FaceEmbedder(Protocol):
    def embed_faces(self, image: bytes) -> Sequence[Embedding]:
        """One embedding per face in the picture, largest face first."""
        ...


class OwnerProfileRepository(Protocol):
    def load(self) -> OwnerProfile: ...

    def save(self, profile: OwnerProfile) -> None: ...

    def delete(self) -> None: ...
