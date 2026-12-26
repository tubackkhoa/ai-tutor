"""Which phones may control the robot.

A phone is let in once with the code on the robot's own screen, so only somebody
in the room can add one. It then keeps a random key; the robot stores its hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from collections.abc import Callable
from pathlib import Path

CODE_DIGITS = 6
WRONG_CODES_ALLOWED = 5
REST_S = 30.0
CODE_LIFE_S = 10 * 60.0
MAX_PHONES = 10


class WrongCodeError(ValueError):
    """The text is for the person holding the phone."""


class Phones:
    def __init__(
        self, path: Path, *, now: Callable[[], float] = time.monotonic
    ) -> None:
        self._path = path
        self._now = now
        self._known = self._load()
        # The code on the screen; None while no phone can be added.
        self.code: str | None = None
        self._code_until = 0.0
        self._wrong = 0
        self._rest_until = 0.0
        if not self._known:
            self.invite()

    def __len__(self) -> int:
        return len(self._known)

    def invite(self) -> None:
        """Show a new code on the screen."""
        self.code = f"{secrets.randbelow(10**CODE_DIGITS):0{CODE_DIGITS}}"
        self._code_until = self._now() + CODE_LIFE_S
        self._wrong = 0

    def stop_inviting(self) -> None:
        """Hide the code, unless nobody could control the robot then."""
        if self._known:
            self.code = None

    def refresh(self) -> None:
        """Called now and then: an old code goes, or is replaced."""
        if self.code is not None and self._now() >= self._code_until:
            self.code = None
            if not self._known:
                self.invite()

    def pair(self, code: str) -> str:
        """The new phone's key."""
        self.refresh()
        if self._now() < self._rest_until:
            raise WrongCodeError("Sai mã nhiều lần. Đợi nửa phút rồi thử lại nhé.")
        if self.code is None:
            raise WrongCodeError(
                "Robot chưa hiện mã. Bấm phím P trên robot, hoặc chọn "
                '"Ghép thêm điện thoại" trên máy đã ghép.'
            )
        if not secrets.compare_digest(code.encode(), self.code.encode()):
            self._wrong += 1
            if self._wrong >= WRONG_CODES_ALLOWED:
                self.invite()
                self._rest_until = self._now() + REST_S
            raise WrongCodeError("Mã chưa đúng. Xem lại mã trên màn hình robot nhé.")
        key = secrets.token_urlsafe(32)
        self._known = [*self._known, _hash(key)][-MAX_PHONES:]
        self._save()
        self.code = None
        return key

    def knows(self, key: str | None) -> bool:
        if not key:
            return False
        wanted = _hash(key)
        return any(secrets.compare_digest(wanted, known) for known in self._known)

    def forget_all(self) -> None:
        self._known = []
        self._save()
        self.invite()

    def _load(self) -> list[str]:
        try:
            keys = json.loads(self._path.read_text(encoding="utf-8"))["phones"]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError):
            # Unreadable: let nobody in and pair again.
            return []
        return [key for key in keys if isinstance(key, str)]

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fresh = self._path.with_suffix(".new")
        fresh.unlink(missing_ok=True)
        descriptor = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump({"phones": self._known}, file)
        os.replace(fresh, self._path)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()
