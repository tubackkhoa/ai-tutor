"""Take [[FACE:id:strength]] tags out of the reply the LLM is streaming.

The model sometimes forgets "FACE:" and writes [[happy:2]]; that counts too.
"""

from __future__ import annotations

import re

from tutor.domain.expression import ExpressionCue

_TAG = re.compile(
    r"\[\[\s*(?:FACE\s*:\s*)?([a-z_]{2,24})\s*(?::\s*([1-3])\s*)?\]\]\s?",
    re.IGNORECASE,
)
_OPEN = "[["
_FACE_OPEN = re.compile(r"\[\[\s*FACE\s*:", re.IGNORECASE)
# Not a face DORA knows, yet nothing to read aloud. "a[[0]]" is ordinary text.
_MALFORMED = re.compile(
    r"\[\[\s*(?:FACE\s*:.*?|[^\W\d][\w\s:]*)\]\]", re.IGNORECASE | re.DOTALL
)
# May still become one of the two above.
_PARTIAL = re.compile(
    r"\[\[\s*(?:FACE\s*:.*|[^\W\d][\w\s:]*\]?)?", re.IGNORECASE | re.DOTALL
)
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
        return self._drain(final=False)

    def flush(self) -> list[str | ExpressionCue]:
        out = self._drain(final=True)
        self._text(out, self._held)
        self._held = ""
        return out

    def _drain(self, *, final: bool) -> list[str | ExpressionCue]:
        out: list[str | ExpressionCue] = []
        while (start := self._held.find(_OPEN)) >= 0:
            self._text(out, self._held[:start])
            self._held = self._held[start:]
            if tag := _TAG.match(self._held):
                # "]]" came last: wait for one more character to swallow its space.
                if (
                    not final
                    and tag.end() == len(self._held)
                    and self._held.endswith("]")
                ):
                    return out
                self._cue(out, tag)
                self._held = self._held[tag.end() :]
            elif malformed := _MALFORMED.match(self._held):
                self._held = self._held[malformed.end() :]
            elif len(self._held) <= _MAX_TAG_CHARS and _PARTIAL.fullmatch(self._held):
                if final and self._held.strip() != _OPEN:
                    self._held = ""
                return out
            elif opening := _FACE_OPEN.match(self._held):
                # It never closes: only the opening goes.
                self._held = self._held[opening.end() :]
            else:
                self._text(out, _OPEN)
                self._held = self._held[len(_OPEN) :]
        keep = len(self._held) - self._held.endswith("[")
        self._text(out, self._held[:keep])
        self._held = self._held[keep:]
        return out

    def _cue(self, out: list[str | ExpressionCue], match: re.Match[str]) -> None:
        name = match.group(1).lower()
        if name in self._allowed and self._left > 0:
            self._left -= 1
            out.append(ExpressionCue(name, int(match.group(2) or 2)))

    @staticmethod
    def _text(out: list[str | ExpressionCue], text: str) -> None:
        if text:
            out.append(text)
