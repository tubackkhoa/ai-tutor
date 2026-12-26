"""Where one profile keeps the hash of its grown-ups' PIN."""

from __future__ import annotations

from typing import Protocol


class PinRepository(Protocol):
    def load(self) -> str | None:
        """The stored hash; None when no PIN was ever set.

        Raises ``ValueError`` or ``OSError`` when there is one that cannot be read:
        a damaged lock must stay locked.
        """
        ...

    def save(self, pin_hash: str) -> None: ...

    def delete(self) -> None: ...
