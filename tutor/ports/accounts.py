"""Accounts that may open DORA when AUTH_REQUIRED=true."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Account:
    # Also the id of the profile that holds this person's voice, face and memories.
    id: str
    name: str
    password_hash: str = field(repr=False)


class AccountRepository(Protocol):
    def get(self, account_id: str) -> Account | None: ...

    def save(self, account: Account) -> None: ...


@dataclass(frozen=True, slots=True)
class TrustedDevice:
    """A browser its owner trusted with the password; holds no usable secret."""

    token_hash: str
    profile_id: str
    # Follows the account's password, so changing it ends the trust.
    stamp: str
    expires_at: float


class TrustedDeviceRepository(Protocol):
    def load(self) -> list[TrustedDevice]: ...

    def save(self, devices: Sequence[TrustedDevice]) -> None: ...
