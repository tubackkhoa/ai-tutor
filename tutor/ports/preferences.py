"""Choices a grown-up makes for one profile, kept in one place."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class StoredPreferences:
    # A value of domain/age_group.py, or whatever an older version wrote.
    age_group: str


class PreferencesRepository(Protocol):
    def load(self) -> StoredPreferences | None:
        """None when nothing was chosen yet, or it cannot be read."""
        ...

    def save(self, preferences: StoredPreferences) -> None: ...
