"""The profile's choices, read on every turn, so a change counts from the next one."""

from __future__ import annotations

import threading

from tutor.domain.age_group import AgeGroup
from tutor.ports.preferences import PreferencesRepository, StoredPreferences


class ProfilePreferences:
    def __init__(self, repository: PreferencesRepository) -> None:
        self._repository = repository
        self._lock = threading.Lock()
        self._age_group: AgeGroup | None = None

    @property
    def age_group(self) -> AgeGroup:
        with self._lock:
            if self._age_group is None:
                stored = self._repository.load()
                try:
                    self._age_group = AgeGroup(stored.age_group if stored else "")
                except ValueError:
                    self._age_group = AgeGroup.EVERYONE
            return self._age_group

    def choose_age_group(self, age_group: AgeGroup) -> AgeGroup:
        """The choice before. A failed save changes nothing."""
        before = self.age_group
        with self._lock:
            self._repository.save(StoredPreferences(age_group=age_group.value))
            self._age_group = age_group
        return before
