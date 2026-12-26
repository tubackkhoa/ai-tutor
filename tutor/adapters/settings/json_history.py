from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from tutor.adapters.access.json_accounts import write_private
from tutor.ports.settings_history import SettingChange

logger = logging.getLogger(__name__)


class JsonSettingsHistoryRepository:
    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> list[SettingChange]:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return [
                SettingChange(
                    at=str(item["at"]),
                    what=str(item["what"]),
                    before=_text(item.get("before")),
                    after=_text(item.get("after")),
                )
                for item in data["changes"]
            ]
        except FileNotFoundError:
            return []
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            # Kept for whoever wants to look at it; a new history starts.
            logger.error("The settings history is damaged: %s", type(exc).__name__)
            os.replace(self._path, self._path.with_suffix(".damaged"))
            return []

    def save(self, changes: Sequence[SettingChange]) -> None:
        data = {"changes": [asdict(change) for change in changes]}
        partial = write_private(self._path, json.dumps(data).encode())
        try:
            os.replace(partial, self._path)
        finally:
            partial.unlink(missing_ok=True)


def _text(value: object) -> str | None:
    return None if value is None else str(value)
