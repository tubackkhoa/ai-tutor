"""Take [[FACE:id:strength]] tags out of the reply the LLM is streaming."""

from __future__ import annotations

import re

from tutor.domain.expression import ExpressionCue

_TAG = re.compile(r"\[\[FACE:([a-z_]{2,24})(?::([1-3]))?\]\]\s?", re.IGNORECASE)
_OPEN = "[[FACE:"
_OPEN_RE = re.compile(re.escape(_OPEN), re.IGNORECASE)
_MAX_TAG_CHARS = 40


class ExpressionTagFilter:
    """feed() returns clean text and cues in the order they appear.

    Only a tail that may still become a tag is held back, so text is not delayed.
    A malformed or overlong tag is dropped; it never reaches the screen or TTS.
    """

    def __init__(self, allowed: frozenset[str], *, max_cues: int = 3) -> None:
        self._allowed = allowed
        self._left = max_cues
        self._held = ""

    def feed(self, delta: str) -> list[str | ExpressionCue]:
        self._held += delta
        out: list[str | ExpressionCue] = []
        while match := _TAG.search(self._held):
            # "]]" came last: wait for one more character to swallow its space.
            if match.end() == len(self._held) and not match.group(0).endswith(" "):
                break
            self._text(out, self._held[: match.start()])
            self._cue(out, match)
            self._held = self._held[match.end() :]
        keep = self._partial_start()
        self._text(out, self._held[:keep])
        self._held = self._held[keep:]
        return out

    def flush(self) -> list[str | ExpressionCue]:
        out: list[str | ExpressionCue] = []
        while match := _TAG.search(self._held):
            self._text(out, self._held[: match.start()])
            self._cue(out, match)
            self._held = self._held[match.end() :]
        cut = self._open_at()
        self._text(out, self._held if cut < 0 else self._held[:cut])
        self._held = ""
        return out

    def _open_at(self) -> int:
        match = _OPEN_RE.search(self._held)
        return match.start() if match else -1

    def _partial_start(self) -> int:
        start = self._open_at()
        if start >= 0:
            end = self._held.find("]]", start)
            if end < 0 and len(self._held) - start <= _MAX_TAG_CHARS:
                return start
            if end >= 0 and _TAG.match(self._held, start):
                return start
            # Malformed: drop up to "]]", or just the opening if it never closes.
            stop = end + 2 if end >= 0 else start + len(_OPEN)
            self._held = self._held[:start] + self._held[stop:]
            return self._partial_start()
        for size in range(min(len(_OPEN) - 1, len(self._held)), 0, -1):
            if _OPEN.startswith(self._held[-size:].upper()):
                return len(self._held) - size
        return len(self._held)

    def _cue(self, out: list[str | ExpressionCue], match: re.Match[str]) -> None:
        name = match.group(1).lower()
        if name in self._allowed and self._left > 0:
            self._left -= 1
            out.append(ExpressionCue(name, int(match.group(2) or 2)))

    @staticmethod
    def _text(out: list[str | ExpressionCue], text: str) -> None:
        if text:
            out.append(text)
