from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SettingChange:
    """Codes and counts only: never a PIN, a sample, a memory or spoken words."""

    # ISO 8601, UTC.
    at: str
    what: str
    before: str | None = None
    after: str | None = None


class SettingsHistoryRepository(Protocol):
    def load(self) -> list[SettingChange]:
        """Oldest first; empty when nothing was changed yet."""
        ...

    def save(self, changes: Sequence[SettingChange]) -> None: ...
