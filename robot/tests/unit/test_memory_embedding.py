"""Memories under a model that knows meaning, and the way there and back."""

import json
import logging
import sqlite3
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.adapters.memory.unigram_tokenizer import UnigramTokenizer
from tutor.application.memory_manager import REFRESH_PER_SEARCH, MemoryManager
from tutor.application.memory_recall import days_mentioned, same_words
from tutor.config import Settings
from tutor.domain.sharing import MemoryScope
from tutor.runtime.embeddings import build_embedder


class MeaningEmbedder:
    """Two dimensions: how much a text is about animals, and the rest."""

    model_id = "fake-meaning"
    min_similarity = 0.5
    knows_meaning = True

    def embed(self, text: str) -> list[float]:
        animal = any(word in text for word in ("mèo", "thú cưng"))
        return [1.0, 0.0] if animal else [0.0, 1.0]

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text)


def _manager(tmp_path: Path, embedder=None) -> MemoryManager:
    return MemoryManager(
        SQLiteMemoryRepository(tmp_path / "m.db"),
        embedder or HashingEmbeddingProvider(),
    )


def _models(tmp_path: Path) -> list[str | None]:
    with sqlite3.connect(tmp_path / "m.db") as connection:
        return [
            row[0] for row in connection.execute("SELECT embedding_model FROM memories")
        ]


def test_meaning_finds_a_memory_without_shared_words(tmp_path: Path) -> None:
    manager = _manager(tmp_path, MeaningEmbedder())
    manager.remember("Người dùng nuôi mèo tên Mun")
    manager.remember("Người dùng tập đàn")

    found = manager.search("bé thú cưng nhà mình", limit=1)

    assert [m.text for m in found] == ["Người dùng nuôi mèo tên Mun"]


def test_close_meaning_never_merges_two_memories(tmp_path: Path) -> None:
    manager = _manager(tmp_path, MeaningEmbedder())
    manager.remember("Người dùng thích mèo mun")
    manager.remember("Người dùng không thích mèo tam thể")
    manager.remember("Người dùng thích mèo mun!")

    assert len(manager.list()) == 2
    assert manager.compact().remaining == 2


def test_changing_the_model_keeps_every_memory(tmp_path: Path) -> None:
    before = _manager(tmp_path)
    count = REFRESH_PER_SEARCH + 4
    for n in range(count):
        before.remember(f"Chuyện {n} kể về món {n * 7}", share="open")
    kept = sorted((m.id, m.text, m.share, m.updated_at) for m in before.list())
    with sqlite3.connect(tmp_path / "m.db") as connection:
        # Rows written before the column existed.
        connection.execute("UPDATE memories SET embedding_model = NULL")

    after = _manager(tmp_path, MeaningEmbedder())
    # Words still find a memory whose vector is not refreshed yet.
    assert after.search("món 77", limit=1, touch=False)[0].text.endswith("77")
    assert _models(tmp_path).count("fake-meaning") == REFRESH_PER_SEARCH
    assert after.refresh_embeddings() == count - REFRESH_PER_SEARCH
    assert set(_models(tmp_path)) == {"fake-meaning"}
    assert sorted((m.id, m.text, m.share, m.updated_at) for m in after.list()) == kept

    back = _manager(tmp_path)
    assert back.refresh_embeddings() == count
    assert sorted((m.id, m.text, m.share, m.updated_at) for m in back.list()) == kept


def test_refreshing_does_not_undo_an_edit(tmp_path: Path) -> None:
    repository = SQLiteMemoryRepository(tmp_path / "m.db")
    manager = MemoryManager(repository, HashingEmbeddingProvider())
    memory = manager.remember("Người dùng thích vẽ")
    assert memory is not None
    manager.update(memory.id, text="Người dùng thích hát")

    repository.save_embedding(
        replace(memory, embedding=[1.0], embedding_model="fake-meaning")
    )

    stored = repository.get_memory(memory.id)
    assert stored is not None and stored.text == "Người dùng thích hát"
    assert stored.embedding_model == "hashing-384"


@pytest.mark.parametrize("embedder", [HashingEmbeddingProvider(), MeaningEmbedder()])
@pytest.mark.parametrize(
    "query",
    [
        "con mèo Mun ở đâu",
        "bé thú cưng nhà mình",
        "meo mun o dau",
        "hôm nay có chuyện gì",
        "lần trước mình nói gì",
        "Lan",
        "xin chào",
    ],
)
def test_no_path_gives_others_a_guarded_memory(
    tmp_path: Path, embedder, query: str
) -> None:
    """Semantic, keyword, linked, pinned, day, episode and upcoming ranks."""
    writer = _manager(tmp_path)
    now = datetime.now(timezone.utc)
    writer.remember("Mèo Mun ở nhà bà Lan", kind="object", entities=("Mun", "Lan"))
    writer.remember("Mèo Mun hay cào Lan", entities=("Lan",), share="ask")
    writer.remember("Tên thật là Mèo Con", importance=0.95)
    writer.remember("Kể chuyện mèo và Lan", kind="episode", share="ask")
    writer.remember("Đưa mèo đi chơi", kind="event", event_at=now + timedelta(hours=2))
    opened = writer.remember("Người dùng vẽ mèo cho Lan", share="open")
    assert opened is not None

    manager = _manager(tmp_path, embedder)
    for _ in range(2):  # before and after the vectors are refreshed
        found = manager.search(query, limit=50, touch=False, scope=MemoryScope.OPEN)
        assert {m.id for m in found} <= {opened.id}
        context = manager.context_for_prompt(query, scope=MemoryScope.OPEN)
        assert "bà" not in context and "cào" not in context and "Tên" not in context
        manager.refresh_embeddings()


@pytest.mark.parametrize("embedder", [HashingEmbeddingProvider(), MeaningEmbedder()])
def test_an_outdated_open_memory_is_not_told_to_others(
    tmp_path: Path, embedder
) -> None:
    manager = _manager(tmp_path, embedder)
    manager.remember("Cái diều ở trên nóc tủ", kind="object", share="open")
    manager.remember("Cái diều ở nhà bác Tư", kind="object", share="private")

    guest = manager.search("cái diều ở đâu", scope=MemoryScope.OPEN, touch=False)
    owner = manager.search("cái diều ở đâu", touch=False)

    assert guest == []
    assert [m.text for m in owner] == ["Cái diều ở nhà bác Tư"]
    # Extraction still sees both, so that it can replace or forget the old one.
    assert len(manager.related("cái diều ở đâu")) == 2


def test_only_statements_with_one_value_are_outdated(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    pairs = [
        ("preference", "Món thích nhất là phở", "Món thích nhất là bún chả"),
        ("event", "Buổi diễn vào ngày 15", "Buổi diễn dời sang ngày 22"),
    ]
    both = [
        ("preference", "Người dùng thích ăn phở", "Người dùng thích ăn bún chả"),
        ("fact", "Bạn của người dùng là Nam", "Bạn của người dùng là Hà"),
        ("event", "Buổi bơi vào thứ hai", "Buổi bơi vào thứ sáu"),
        ("object", "Con gấu ở kệ", "Con thỏ ở kệ"),
    ]
    for kind, old, new in pairs + both:
        manager.remember(old, kind=kind)
        manager.remember(new, kind=kind)

    found = {m.text for m in manager.search("người dùng món buổi con", limit=50)}
    found |= {m.text for m in manager.search("bạn Nam Hà phở bơi diễn", limit=50)}

    for _, old, new in pairs:
        assert old not in found and new in found
    for _, old, new in both:
        assert old in found and new in found


def test_days_in_speech_and_without_accents() -> None:
    today = date(2026, 3, 11)  # a Wednesday

    def march(*days: int) -> set[date]:
        return {date(2026, 3, d) for d in days}

    for text, days in {
        "hôm qua mình làm gì": march(10),
        "hom qua minh lam gi": march(10),
        "mai mình phải nộp gì": march(12),
        "bạn Mai thích gì": set(),
        "ngày kia có gì": march(13),
        "ba hôm trước mình đi đâu": march(8),
        "chủ nhật vừa rồi": march(8),
        "thứ sáu này": march(13),
        "thứ ba tuần sau": march(17),
        "thứ năm tuần trước": march(5),
        "thứ hai mình học gì": march(9, 16),
        "cuối tuần trước": march(7, 8),
        "cuối tuần này": march(14, 15),
        "mình ba tuổi": set(),
        "tháng 13": set(),
    }.items():
        assert days_mentioned(text, today) == days, text
    assert date(2026, 2, 28) in days_mentioned("tháng trước", today)
    assert date(2025, 12, 24) in days_mentioned("cuối tháng mười hai", today)
    assert date(2026, 12, 24) in days_mentioned("tháng chạp", date(2026, 11, 1))
    # "tháng sáu" folds to "tháng sau": both June and next month count.
    assert date(2026, 6, 1) in days_mentioned("tháng sáu", today)


def test_same_words() -> None:
    assert same_words("Thích mèo, nhé", "thích MÈO nhé!")
    assert not same_words("thích mèo", "không thích mèo")


def test_unigram_tokenizer_takes_the_likeliest_pieces(tmp_path: Path) -> None:
    pieces = ["<s>", "<pad>", "</s>", "<unk>", "▁", "▁con", "▁mèo", "m", "èo", "▁c"]
    scores = [0, 0, 0, 0, -3, -4, -9, -5, -6, -5]
    path = tmp_path / "tokenizer.json"
    path.write_text(
        json.dumps({"model": {"vocab": [list(x) for x in zip(pieces, scores)]}})
    )
    tokenizer = UnigramTokenizer(path)

    assert tokenizer.encode(" con   mèo ", 128) == [0, 5, 6, 2]
    assert tokenizer.encode("con zz", 128) == [0, 5, 4, 3, 2]
    assert tokenizer.encode("con con con con", 4) == [0, 5, 5, 2]


@pytest.mark.parametrize("broken", [False, True])
def test_missing_or_broken_model_falls_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, broken: bool
) -> None:
    folder = tmp_path / "minilm"
    if broken:
        folder.mkdir()
        (folder / "model.onnx").write_bytes(b"not a model")
        (folder / "tokenizer.json").write_text("{}")
    settings = replace(
        Settings.from_env(env={}, root=tmp_path),
        memory_embedding="minilm",
        memory_embedding_model=folder,
    )

    with caplog.at_level(logging.WARNING):
        embedder = build_embedder(settings)

    assert embedder.model_id == "hashing-384"
    assert "compared by letters" in caplog.text


def test_the_model_is_off_unless_asked_for(tmp_path: Path) -> None:
    settings = Settings.from_env(env={}, root=tmp_path)

    assert settings.memory_embedding == "hashing"
    assert build_embedder(settings).model_id == "hashing-384"
    with pytest.raises(ValueError, match="MEMORY_EMBEDDING"):
        Settings.from_env(env={"MEMORY_EMBEDDING": "gpt"}, root=tmp_path)


def test_recall_does_not_get_worse_on_the_invented_child() -> None:
    from scripts import eval_memory

    data = eval_memory.load()
    rows = eval_memory.run(HashingEmbeddingProvider(), data)
    result = eval_memory.score([row for row in rows if row[0] == "heldout"])

    # Measured 2026-12-25: 0.80, 0.71 and no outdated memory (before: 0.72, 0.55, 6).
    assert result["recall@5"] >= 0.78
    assert result["mrr"] >= 0.68
    assert result["old"] == 0
