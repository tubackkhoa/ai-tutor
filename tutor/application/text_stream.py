from __future__ import annotations

import re

from tutor.domain.speech_text import NON_TTS_PREFIXES, clean_for_tts

SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")
CLAUSE_END_RE = re.compile(r"[,;:\u2013\u2014]\s")
# Only the first chunk of a reply may break at a clause: it decides how soon
# the child hears a voice, while later clauses keep natural sentence prosody.
FIRST_CLAUSE_MIN_CHARS = 48


class SentenceTTSSplitter:
    """Incrementally extract speakable sentences from streamed LLM text."""

    def __init__(self) -> None:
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
            sentence_done = len(self.pending_speak) >= 14 and SENTENCE_END_RE.search(
                tail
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
        chunk = clean_for_tts(text)
        if chunk:
            ready.append(chunk)
            self.first_chunk_emitted = True

    def flush(self) -> list[str]:
        ready: list[str] = []
        self._finalize_line(ready)
        return ready
