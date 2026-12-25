from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.memory.unigram_tokenizer import UnigramTokenizer

MAX_TOKENS = 128


class OnnxSentenceEmbedder:
    """A small sentence-embedding model on one CPU thread, loaded on first use."""

    knows_meaning = True

    def __init__(
        self,
        folder: Path,
        *,
        min_similarity: float,
        query_prefix: str = "",
        memory_prefix: str = "",
        threads: int = 1,
    ) -> None:
        self.model_id = folder.name
        self.min_similarity = min_similarity
        self._folder = folder
        self._query_prefix = query_prefix
        self._memory_prefix = memory_prefix
        self._threads = threads
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: UnigramTokenizer | None = None

    def embed(self, text: str) -> list[float]:
        return self._vector(self._memory_prefix + text)

    def embed_query(self, text: str) -> list[float]:
        return self._vector(self._query_prefix + text)

    def _vector(self, text: str) -> list[float]:
        with self._lock:
            if self._session is None:
                self._load()
            ids = np.array([self._tokenizer.encode(text, MAX_TOKENS)], dtype=np.int64)
            hidden = self._session.run(
                None,
                {
                    "input_ids": ids,
                    "attention_mask": np.ones_like(ids),
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0][0]
        vector = hidden.mean(axis=0)
        vector = vector / (np.linalg.norm(vector) or 1.0)
        # Five decimals keep the stored text short and change no ranking.
        return [round(float(value), 5) for value in vector]

    def _load(self) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self._threads
        options.inter_op_num_threads = 1
        tokenizer = UnigramTokenizer(self._folder / "tokenizer.json")
        self._session = onnxruntime.InferenceSession(
            str(self._folder / "model.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = tokenizer
