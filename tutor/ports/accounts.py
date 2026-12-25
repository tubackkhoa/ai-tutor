"""Accounts that may open DORA when AUTH_REQUIRED=true."""

from __future__ import annotations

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
