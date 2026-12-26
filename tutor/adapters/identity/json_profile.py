from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

from tutor.ports.identity import OwnerProfile


class JsonOwnerProfileRepository:
    """The owner's embeddings in one private local file."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> OwnerProfile:
        if not self._path.exists():
            return OwnerProfile()
        data = json.loads(self._path.read_text(encoding="utf-8"))
        return OwnerProfile(
            voices=tuple(tuple(map(float, item)) for item in data.get("voices", [])),
            faces=tuple(tuple(map(float, item)) for item in data.get("faces", [])),
            voice_model=str(data.get("voice_model", "")),
        )

    def save(self, profile: OwnerProfile) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._path.with_suffix(".partial")
        partial.unlink(missing_ok=True)
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(asdict(profile), file)
        os.replace(partial, self._path)

    def delete(self) -> None:
        self._path.unlink(missing_ok=True)
