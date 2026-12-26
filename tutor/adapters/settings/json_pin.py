from __future__ import annotations

import json
import os
from pathlib import Path

from tutor.adapters.access.json_accounts import write_private


class JsonPinRepository:
    """The PIN's hash in a small private file next to the profile's settings."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> str | None:
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            return str(json.loads(text)["pin"])
        except (KeyError, TypeError) as exc:
            raise ValueError("The PIN file is damaged") from exc

    def save(self, pin_hash: str) -> None:
        partial = write_private(self._path, json.dumps({"pin": pin_hash}).encode())
        try:
            os.replace(partial, self._path)
        finally:
            partial.unlink(missing_ok=True)

    def delete(self) -> None:
        self._path.unlink(missing_ok=True)
