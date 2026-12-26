from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from tutor.adapters.access.json_accounts import write_private
from tutor.ports.preferences import StoredPreferences

logger = logging.getLogger(__name__)


class JsonPreferencesRepository:
    """One small private file per profile."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> StoredPreferences | None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return StoredPreferences(age_group=str(data["age_group"]))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # The talk goes on as usual; a grown-up can choose again.
            logger.warning("Unreadable preferences: %s", type(exc).__name__)
            return None

    def save(self, preferences: StoredPreferences) -> None:
        data = json.dumps({"age_group": preferences.age_group}).encode()
        partial = write_private(self._path, data)
        try:
            os.replace(partial, self._path)
        finally:
            partial.unlink(missing_ok=True)
