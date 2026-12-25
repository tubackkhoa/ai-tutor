"""Trusted devices in one private local file; tokens are stored as hashes only."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from tutor.adapters.access.json_accounts import write_private
from tutor.ports.accounts import TrustedDevice

logger = logging.getLogger(__name__)


class JsonTrustedDeviceRepository:
    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> list[TrustedDevice]:
        """An unreadable file trusts no device; passwords still work."""
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return [
                TrustedDevice(
                    token_hash=str(item["token_hash"]),
                    profile_id=str(item["profile_id"]),
                    stamp=str(item["stamp"]),
                    expires_at=float(item["expires_at"]),
                )
                for item in data["devices"]
            ]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.error("Cannot read the trusted devices: %s", type(exc).__name__)
            return []

    def save(self, devices: Sequence[TrustedDevice]) -> None:
        payload = {"devices": [asdict(device) for device in devices]}
        partial = write_private(self._path, json.dumps(payload, indent=2).encode())
        os.replace(partial, self._path)
