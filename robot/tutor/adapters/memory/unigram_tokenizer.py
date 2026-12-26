from __future__ import annotations

import json
import unicodedata
from pathlib import Path

START, END, UNKNOWN = 0, 2, 3
# Worse than any known piece, so it is used only when nothing else fits.
UNKNOWN_PENALTY = 10.0


class UnigramTokenizer:
    """The tokenizer of XLM-R style models, read from their ``tokenizer.json``.

    The ``tokenizers`` package gives the same ids for speech but takes about
    380 MB of memory for this vocabulary; this takes about 150 MB.
    """

    def __init__(self, path: Path) -> None:
        with path.open(encoding="utf-8") as file:
            vocabulary = json.load(file)["model"]["vocab"]
        self._pieces = {
            piece: (score, number) for number, (piece, score) in enumerate(vocabulary)
        }
        self._longest = max(map(len, self._pieces))
        self._unknown = min(s for s, _ in self._pieces.values()) - UNKNOWN_PENALTY

    def encode(self, text: str, limit: int) -> list[int]:
        words = unicodedata.normalize("NFKC", text).split()
        ids = [number for word in words for number in self._split(f"▁{word}")]
        return [START, *ids[: limit - 2], END]

    def _split(self, word: str) -> list[int]:
        """The most likely way to cut a word into known pieces (Viterbi)."""
        best: list[tuple[float, int, int]] = [(0.0, 0, UNKNOWN)]
        for end in range(1, len(word) + 1):
            options = [(best[end - 1][0] + self._unknown, end - 1, UNKNOWN)]
            for start in range(max(0, end - self._longest), end):
                if known := self._pieces.get(word[start:end]):
                    options.append((best[start][0] + known[0], start, known[1]))
            best.append(max(options))
        ids: list[int] = []
        end = len(word)
        while end:
            _, start, number = best[end]
            # Neighbouring unknown characters become one unknown piece.
            if not (number == UNKNOWN and ids and ids[-1] == UNKNOWN):
                ids.append(number)
            end = start
        return ids[::-1]
