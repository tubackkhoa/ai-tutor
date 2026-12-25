from __future__ import annotations

import json
import logging
import os
import secrets
import tempfile
from contextlib import suppress
from pathlib import Path

from tutor.ports.accounts import Account

logger = logging.getLogger(__name__)

SESSION_KEY_BYTES = 32


class JsonAccountRepository:
    """``accounts.json`` (0600). Edits take effect without a restart."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._seen: tuple[int, int, int] | None = None
        self._accounts: dict[str, Account] = {}

    def get(self, account_id: str) -> Account | None:
        """Unreadable accounts let nobody in instead of failing open."""
        try:
            info = self._path.stat()
            seen = (info.st_mtime_ns, info.st_size, info.st_ino)
            if seen != self._seen:
                self._accounts, self._seen = self._load(), seen
        except FileNotFoundError:
            self._accounts, self._seen = {}, None
        except (OSError, ValueError) as exc:
            # The type only: the file holds password hashes.
            logger.error("Cannot read the accounts file: %s", type(exc).__name__)
            self._accounts, self._seen = {}, None
        return self._accounts.get(account_id)

    def save(self, account: Account) -> None:
        # Raises on a damaged file rather than replacing everyone's accounts.
        accounts = self._load() if self._path.exists() else {}
        accounts[account.id] = account
        payload = {
            "accounts": {
                item.id: {"name": item.name, "password": item.password_hash}
                for item in accounts.values()
            }
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        partial = _write_private(self._path, text.encode())
        os.replace(partial, self._path)

    def _load(self) -> dict[str, Account]:
        data = json.loads(self._path.read_text(encoding="utf-8"))
        try:
            return {
                account_id: Account(
                    id=account_id,
                    name=str(item["name"]),
                    password_hash=str(item["password"]),
                )
                for account_id, item in data["accounts"].items()
            }
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{self._path} is damaged") from exc


def load_or_create_session_key(path: Path) -> bytes:
    """32 random bytes made on first start; deleting the file logs everyone out."""
    if not path.exists():
        partial = _write_private(path, secrets.token_bytes(SESSION_KEY_BYTES))
        try:
            # Unlike a rename, a link never replaces a key another process made.
            with suppress(FileExistsError):
                os.link(partial, path)
        finally:
            partial.unlink()
    os.chmod(path, 0o600)
    key = path.read_bytes()
    if len(key) != SESSION_KEY_BYTES:
        raise ValueError(
            f"{path} must hold {SESSION_KEY_BYTES} bytes; delete it to make a new key."
        )
    return key


def make_private_dir(path: Path) -> None:
    """A profile's folder; the databases inside are briefly created 0644."""
    path.mkdir(parents=True, exist_ok=True)
    for folder in (path.parent, path):
        os.chmod(folder, 0o700)


def _write_private(target: Path, data: bytes) -> Path:
    """Write next to ``target`` with mode 0600 (mkstemp's own)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=target.parent, prefix=f"{target.name}.", suffix=".partial"
    )
    with os.fdopen(descriptor, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    return Path(name)
