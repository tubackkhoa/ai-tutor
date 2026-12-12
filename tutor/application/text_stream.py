from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from tutor.domain.prompts import LOOK_MARKER
from tutor.domain.speech_text import NON_TTS_PREFIXES, clean_for_tts

SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")
# "4." may be the start of "4.950.000" or "1.5": wait for the next character.
NUMBER_DOT_RE = re.compile(r"\d\.")
CLAUSE_END_RE = re.compile(r"[,;:\u2013\u2014]\s")
# Only the first chunk of a reply may break at a clause: it decides how soon
# the child hears a voice, while later clauses keep natural sentence prosody.
FIRST_CLAUSE_MIN_CHARS = 48


class SentenceTTSSplitter:
    """Incrementally extract speakable sentences from streamed LLM text."""

    def __init__(self, normalize: Callable[[str], str] | None = None) -> None:
        # Optional rewrite before cleaning, e.g. numbers to Vietnamese words;
        # it must see "*098#" and "đ/tháng" before symbols are stripped.
        self._normalize = normalize
        self.line_buf = ""
        self.pending_speak = ""
        self.skip_line = False
        self.prefix_checked = False
        self.first_chunk_emitted = False

    def feed(self, delta: str) -> list[str]:
        ready: list[str] = []

        for char in delta:
            if char == "\n":
                self._finalize_line(ready)
                continue

            self.line_buf += char

            if self.skip_line:
                continue

            stripped = self.line_buf.lstrip()
            if not self.prefix_checked:
                lower = stripped.lower()
                if any(lower.startswith(prefix) for prefix in NON_TTS_PREFIXES):
                    self.skip_line = True
                    self.pending_speak = ""
                    continue
                if len(stripped) >= 13:
                    self.prefix_checked = True
                    self.pending_speak = stripped
                continue

            self.pending_speak += char
            tail = self.pending_speak[-2:]
            sentence_done = (
                len(self.pending_speak) >= 14
                and SENTENCE_END_RE.search(tail)
                and not NUMBER_DOT_RE.fullmatch(tail)
            )
            first_clause_done = (
                not self.first_chunk_emitted
                and len(self.pending_speak) >= FIRST_CLAUSE_MIN_CHARS
                and CLAUSE_END_RE.fullmatch(tail)
            )
            if sentence_done or first_clause_done:
                self._emit(self.pending_speak, ready)
                self.pending_speak = ""

        return ready

    def _finalize_line(self, ready: list[str]) -> None:
        if not self.skip_line:
            candidate = (
                self.pending_speak if self.prefix_checked else self.line_buf.lstrip()
            )
            lower = candidate.lower()
            if candidate and not any(
                lower.startswith(prefix) for prefix in NON_TTS_PREFIXES
            ):
                self._emit(candidate, ready)

        self.line_buf = ""
        self.pending_speak = ""
        self.skip_line = False
        self.prefix_checked = False

    def _emit(self, text: str, ready: list[str]) -> None:
        if self._normalize is not None:
            text = self._normalize(text)
        chunk = clean_for_tts(text)
        if chunk:
            ready.append(chunk)
            self.first_chunk_emitted = True

    def flush(self) -> list[str]:
        ready: list[str] = []
        self._finalize_line(ready)
        return ready


@dataclass(frozen=True, slots=True)
class LookResult:
    text: str
    requested: bool = False
    decided: bool = True


class LookRequestFilter:
    """Detect the model's "[[LOOK]]" request at the start of a streamed reply.

    While the opening could still become the marker, text is held back (at most
    len(LOOK_MARKER) characters, usually only when the reply starts with "[").
    A marker anywhere later is stripped and ignored, so it can never reach the
    screen, TTS, or history.
    """

    def __init__(self, *, enabled: bool) -> None:
        self._probing = enabled
        self._held = ""

    def feed(self, delta: str) -> LookResult:
        self._held += delta
        if self._probing:
            opening = self._held.lstrip()
            if not opening or (
                LOOK_MARKER.startswith(opening) and opening != LOOK_MARKER
            ):
                return LookResult(text="", decided=False)
            self._probing = False
            if opening.startswith(LOOK_MARKER):
                self._held = ""
                return LookResult(text="", requested=True)
        return LookResult(text=self._release())

    def flush(self) -> str:
        self._probing = False
        text = self._held.replace(LOOK_MARKER, "")
        self._held = ""
        return text

    def _release(self) -> str:
        text = self._held.replace(LOOK_MARKER, "")
        # Keep a trailing partial marker until the next delta completes it.
        keep = 0
        for size in range(min(len(LOOK_MARKER) - 1, len(text)), 0, -1):
            if LOOK_MARKER.startswith(text[-size:]):
                keep = size
                break
        self._held = text[len(text) - keep :] if keep else ""
        return text[: len(text) - keep] if keep else text
