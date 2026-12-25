"""Who may use DORA: passwords, signed sessions and login attempt limits.

Everything here is provider- and framework-neutral; the HTTP and WebSocket gate
is ``tutor/api/access.py``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import re
import secrets
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from tutor.ports.accounts import Account, AccountRepository

# The profile used while AUTH_REQUIRED=false: the original memory and owner files.
# No account may carry this name, or it would open data nobody claimed.
DEFAULT_PROFILE = "default"
_PROFILE_ID = re.compile(r"[a-z0-9_-]{2,32}")

MIN_PASSWORD_CHARS = 10
_SCRYPT = {"n": 2**15, "r": 8, "p": 1, "maxmem": 64 * 1024 * 1024}
_SALT_BYTES = 16

MAX_FAILURES_PER_CLIENT = 5
MAX_FAILURES_TOTAL = 30
FAILURE_WINDOW_SECONDS = 300.0


class WrongLoginError(Exception):
    """Unknown profile or wrong password; callers must not tell which."""


class TooManyAttemptsError(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__("Too many failed logins")
        self.retry_after = retry_after


def valid_account_id(value: str) -> bool:
    return bool(_PROFILE_ID.fullmatch(value)) and value != DEFAULT_PROFILE


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(_SALT_BYTES)
    return f"scrypt${salt.hex()}${_derive(password, salt).hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt, digest = stored.split("$")
        expected = bytes.fromhex(digest)
        if scheme != "scrypt" or not expected:
            return False
        return hmac.compare_digest(_derive(password, bytes.fromhex(salt)), expected)
    except ValueError:
        return False


def _derive(password: str, salt: bytes) -> bytes:
    # Vietnamese keyboards type the same accented letter in different code points.
    text = unicodedata.normalize("NFC", password)
    return hashlib.scrypt(text.encode("utf-8"), salt=salt, **_SCRYPT)


@dataclass(frozen=True, slots=True)
class Session:
    profile_id: str
    # Follows the account's password, so changing it ends older sessions.
    stamp: str
    nonce: str
    expires_at: float


class Sessions:
    """Signed session tokens; nothing is stored but the tokens logged out early."""

    def __init__(
        self, key: bytes, *, days: int = 14, clock: Callable[[], float] = time.time
    ) -> None:
        if len(key) < 32:
            raise ValueError("The session key must have at least 32 bytes.")
        self._key, self._clock = key, clock
        self.max_age_seconds = days * 86_400
        self._revoked: dict[str, float] = {}

    def issue(self, profile_id: str, stamp: str) -> str:
        data = {
            "p": profile_id,
            "v": stamp,
            "iat": int(self._clock()),
            "n": secrets.token_hex(16),
        }
        body = _b64(json.dumps(data, separators=(",", ":")).encode())
        return f"{body}.{self._sign(body)}"

    def read(self, token: str | None) -> Session | None:
        """The session, or None when missing, altered, expired or logged out."""
        body, _, signature = (token or "").partition(".")
        if not hmac.compare_digest(
            self._sign(body).encode(), signature.encode("utf-8", "replace")
        ):
            return None
        try:
            data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            session = Session(
                profile_id=data["p"],
                stamp=data["v"],
                nonce=data["n"],
                expires_at=data["iat"] + self.max_age_seconds,
            )
            age = self._clock() - data["iat"]
        except (ValueError, KeyError, TypeError):
            return None
        if not 0 <= age < self.max_age_seconds or session.nonce in self._revoked:
            return None
        return session

    def revoke(self, session: Session) -> None:
        """End one session early (kept in memory until the token expires)."""
        now = self._clock()
        self._revoked = {
            nonce: expires for nonce, expires in self._revoked.items() if expires > now
        }
        self._revoked[session.nonce] = session.expires_at

    def _sign(self, body: str) -> str:
        message = body.encode("utf-8", "replace")
        return _b64(hmac.new(self._key, message, hashlib.sha256).digest())


class LoginLimiter:
    """Failed logins per (client, profile) and for the whole server.

    An attempt counts from the moment it is admitted and is forgiven when the
    password was right, so parallel guesses cannot slip past the limit.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._attempts: list[tuple[float, tuple[str, str]]] = []

    def admit(self, key: tuple[str, str]) -> None:
        now = self._clock()
        self._attempts = [
            attempt
            for attempt in self._attempts
            if now - attempt[0] < FAILURE_WINDOW_SECONDS
        ]
        mine = [at for at, owner in self._attempts if owner == key]
        blocking = None
        if len(self._attempts) >= MAX_FAILURES_TOTAL:
            blocking = self._attempts[0][0]
        if len(mine) >= MAX_FAILURES_PER_CLIENT:
            blocking = max(blocking or mine[0], mine[0])
        if blocking is not None:
            raise TooManyAttemptsError(blocking + FAILURE_WINDOW_SECONDS - now)
        self._attempts.append((now, key))

    def forgive(self, key: tuple[str, str]) -> None:
        self._attempts = [attempt for attempt in self._attempts if attempt[1] != key]


class AccessControl:
    def __init__(
        self,
        accounts: AccountRepository,
        sessions: Sessions,
        limiter: LoginLimiter | None = None,
    ) -> None:
        self._accounts = accounts
        self._sessions = sessions
        self._limiter = limiter or LoginLimiter()
        # scrypt takes 32 MB and a core for a moment: one at a time.
        self._hashing = asyncio.Semaphore(1)
        self._nobody = hash_password(secrets.token_hex(16))

    @property
    def session_seconds(self) -> int:
        return self._sessions.max_age_seconds

    async def login(self, profile_id: str, password: str, *, client: str) -> str:
        """A session token. Unknown profiles cost the same time as wrong passwords."""
        key = (client, profile_id)
        self._limiter.admit(key)
        account = self._account(profile_id)
        async with self._hashing:
            matches = await asyncio.to_thread(
                verify_password,
                password,
                account.password_hash if account else self._nobody,
            )
        if account is None or not matches:
            raise WrongLoginError
        self._limiter.forgive(key)
        return self._sessions.issue(account.id, _stamp(account))

    def account_for(self, token: str | None) -> Account | None:
        """The live account behind a session token."""
        session = self._sessions.read(token)
        account = self._account(session.profile_id) if session else None
        if account is None or not hmac.compare_digest(_stamp(account), session.stamp):
            return None
        return account

    def logout(self, token: str | None) -> None:
        session = self._sessions.read(token)
        if session is not None:
            self._sessions.revoke(session)

    def _account(self, profile_id: str) -> Account | None:
        return self._accounts.get(profile_id) if valid_account_id(profile_id) else None


def _stamp(account: Account) -> str:
    return hashlib.sha256(account.password_hash.encode()).hexdigest()[:16]


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()
