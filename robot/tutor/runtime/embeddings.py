"""Choose how memories are compared (MEMORY_EMBEDDING)."""

from __future__ import annotations

import logging
from pathlib import Path

from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.config import Settings
from tutor.ports.memory import EmbeddingProvider

logger = logging.getLogger(__name__)

# Chosen on the tune half of scripts/eval_memory.py.
MINILM_MIN_SIMILARITY = 0.35


def build_embedder(settings: Settings) -> EmbeddingProvider:
    """The configured embedder, or hashing when its model cannot be used."""
    if settings.memory_embedding != "minilm":
        return HashingEmbeddingProvider()
    folder = settings.memory_embedding_model
    try:
        embedder = load_minilm(folder)
        # Loads the model now, so that a broken file shows here and not in a turn.
        embedder.embed_query("xin chào")
    except Exception as exc:  # noqa: BLE001 - memory must work without the model
        logger.warning(
            "MEMORY_EMBEDDING=minilm but %s cannot be used (%s); memories are "
            "compared by letters. Run robot/scripts/setup_edge_models.py "
            "--with-memory-embedding and restart.",
            folder,
            type(exc).__name__,
        )
        return HashingEmbeddingProvider()
    return embedder


def load_minilm(folder: Path) -> EmbeddingProvider:
    from tutor.adapters.memory.onnx_sentence import OnnxSentenceEmbedder

    return OnnxSentenceEmbedder(folder, min_similarity=MINILM_MIN_SIMILARITY)
