from __future__ import annotations

import hashlib
import math
import re
import unicodedata

TOKEN_RE = re.compile(r"[\w']+", re.UNICODE)


class HashingEmbeddingProvider:
    """Deterministic local semantic feature hashing without model downloads."""

    # It compares letters, not meaning: the keyword ranking knows more.
    min_similarity = 0.08
    knows_meaning = False

    def __init__(self, dimensions: int = 384) -> None:
        self._dimensions = dimensions
        self.model_id = f"hashing-{dimensions}"

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)

    def embed(self, text: str) -> list[float]:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        tokens = TOKEN_RE.findall(normalized)
        values = [0.0] * self._dimensions

        features: list[tuple[str, float]] = []
        features.extend((f"word:{token}", 1.0) for token in tokens)
        compact = " ".join(tokens)
        features.extend(
            (f"tri:{compact[index:index + 3]}", 0.35)
            for index in range(max(0, len(compact) - 2))
        )
        if len(tokens) > 1:
            features.extend(
                (f"bi:{tokens[index]}:{tokens[index + 1]}", 0.65)
                for index in range(len(tokens) - 1)
            )

        for feature, weight in features:
            digest = hashlib.blake2b(
                feature.encode("utf-8"),
                digest_size=8,
            ).digest()
            index = int.from_bytes(digest, "big") % self._dimensions
            sign = 1.0 if digest[0] & 1 else -1.0
            values[index] += sign * weight

        norm = math.sqrt(sum(value * value for value in values))
        if norm:
            values = [value / norm for value in values]
        return values
