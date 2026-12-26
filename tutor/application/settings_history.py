"""What was changed in a profile's settings, and when, for the grown-ups to read."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from enum import Enum

from tutor.ports.settings_history import SettingChange, SettingsHistoryRepository

logger = logging.getLogger(__name__)

MAX_CHANGES = 200
# Samples come one by one; recording three of them is one change.
SAME_SITTING = timedelta(minutes=10)


class Setting(str, Enum):
    AGE_GROUP = "age_group"
    VOICE_SAMPLES = "voice_samples"
    FACE_SAMPLES = "face_samples"
    OWNER_FORGOTTEN = "owner_forgotten"
    PIN_SET = "pin_set"
    PIN_CHANGED = "pin_changed"
    # Replaced with the account's password, without the old one.
    PIN_RESET = "pin_reset"
    PIN_REMOVED = "pin_removed"


_COUNTED = frozenset({Setting.VOICE_SAMPLES, Setting.FACE_SAMPLES})


class SettingsHistory:
    def __init__(
        self,
        repository: SettingsHistoryRepository,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._repository = repository
        self._clock = clock
        self._lock = threading.Lock()

    def newest_first(self) -> list[SettingChange]:
        with self._lock:
            return self._repository.load()[::-1]

    def record(
        self, what: Setting, before: object = None, after: object = None
    ) -> None:
        """The change itself is already made, so a full disk must not undo it."""
        now = self._clock()
        change = SettingChange(
            at=now.isoformat(timespec="seconds"),
            what=what.value,
            before=None if before is None else str(before),
            after=None if after is None else str(after),
        )
        with self._lock:
            try:
                changes = self._repository.load()
                last = changes[-1] if changes else None
                if what in _COUNTED and last and self._same_sitting(last, change, now):
                    changes[-1] = SettingChange(
                        change.at, change.what, last.before, change.after
                    )
                else:
                    changes.append(change)
                self._repository.save(changes[-MAX_CHANGES:])
            except OSError as exc:
                logger.error("Cannot record a change: %s", type(exc).__name__)

    @staticmethod
    def _same_sitting(
        last: SettingChange, change: SettingChange, now: datetime
    ) -> bool:
        if last.what != change.what:
            return False
        try:
            return timedelta() <= now - datetime.fromisoformat(last.at) <= SAME_SITTING
        except (ValueError, TypeError):
            return False
