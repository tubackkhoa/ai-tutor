"""Keep reply audio flowing when speech synthesis is barely faster than playback.

Sentence-level engines (VieNeu v3 Nano) return audio only once a whole piece
is synthesized. On a small CPU a long sentence after a short one can take
longer to synthesize than the audio already queued in the browser, so playback
stalls. The pacer learns this turn's synthesis speed and, only when the queued
audio would run out first, speaks a long sentence in pieces: at punctuation,
else just before a joining word such as "khi" or "and".
Fast engines (Piper) never need it, so their sentences stay whole.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable

CLAUSE_BREAK_RE = re.compile(r"[,;:–—]\s+")
# Without punctuation, a speaker would breathe before a joining word. Words
# that often sit inside a phrase ("nên", "mà", "rồi", "là") are left out.
CONJUNCTION_BREAK_RE = re.compile(
    r"\s(?=(?:và|nhưng|còn|khi|thì|vì|để|hoặc|nếu|"
    r"and|but|so|because|when|or|if|then)\s)",
    re.IGNORECASE,
)
# Shorter pieces cost a full synthesis call each and break the prosody.
MIN_PIECE_CHARS = 12


class SpeechPacer:
    """Track queued playback and synthesis speed for one reply."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._play_end: float | None = None
        self._seconds_per_char: float | None = None

    def audio_sent(self, seconds: float) -> None:
        """Record audio handed to the browser, which plays it back to back."""
        now = self._clock()
        start = now if self._play_end is None else max(self._play_end, now)
        self._play_end = start + seconds

    def synthesized(self, *, chars: int, elapsed: float) -> None:
        """Record how long one piece took, including the engine's fixed cost."""
        if chars <= 0 or elapsed <= 0:
            return
        rate = elapsed / chars
        previous = self._seconds_per_char
        self._seconds_per_char = rate if previous is None else (previous + rate) / 2

    def buffered_seconds(self) -> float:
        if self._play_end is None:
            return 0.0
        return max(0.0, self._play_end - self._clock())

    def next_piece(self, text: str) -> tuple[str, str]:
        """The part to synthesize now and the rest, kept for the next call."""
        rate = self._seconds_per_char
        if rate is None or self._play_end is None:
            return text, ""
        budget = self.buffered_seconds()
        if rate * len(text) <= budget:
            return text, ""
        cuts = _cuts(CLAUSE_BREAK_RE, text) or _cuts(CONJUNCTION_BREAK_RE, text)
        if not cuts:
            return text, ""
        fitting = [cut for cut in cuts if rate * cut <= budget]
        cut = fitting[-1] if fitting else cuts[0]
        return text[:cut].rstrip(), text[cut:].lstrip()


def _cuts(pattern: re.Pattern[str], text: str) -> list[int]:
    return [
        match.end()
        for match in pattern.finditer(text)
        if MIN_PIECE_CHARS <= match.end() <= len(text) - MIN_PIECE_CHARS
    ]
