from __future__ import annotations

import re

from tutor.domain.speech_text import NON_TTS_PREFIXES, clean_for_tts

SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


class SentenceTTSSplitter:
    """Incrementally extract speakable sentences from streamed LLM text."""

    def __init__(self) -> None:
        self.line_buf = ""
        self.pending_speak = ""
        self.skip_line = False
        self.prefix_checked = False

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
            if len(self.pending_speak) >= 14 and SENTENCE_END_RE.search(
                self.pending_speak[-2:]
            ):
                chunk = clean_for_tts(self.pending_speak)
                if chunk:
                    ready.append(chunk)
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
                chunk = clean_for_tts(candidate)
                if chunk:
                    ready.append(chunk)

        self.line_buf = ""
        self.pending_speak = ""
        self.skip_line = False
        self.prefix_checked = False

    def flush(self) -> list[str]:
        ready: list[str] = []
        self._finalize_line(ready)
        return ready
