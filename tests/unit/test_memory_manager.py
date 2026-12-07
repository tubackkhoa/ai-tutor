import sqlite3
from pathlib import Path

from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.application.memory_manager import MemoryManager


def _manager(tmp_path: Path) -> MemoryManager:
    return MemoryManager(
        SQLiteMemoryRepository(tmp_path / "memory.db"),
        HashingEmbeddingProvider(),
    )


def test_memory_deduplicates_and_retrieves_relevant_preference(
    tmp_path: Path,
) -> None:
    manager = _manager(tmp_path)

    manager.remember("Người dùng thích màu xanh", kind="preference")
    manager.remember("người dùng thích MÀU XANH", kind="preference")

    memories = manager.list()
    assert len(memories) == 1
    assert manager.search("màu xanh yêu thích")[0].text.casefold().endswith("màu xanh")


def test_sensitive_information_is_not_stored(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    assert manager.remember("My email is person@example.com") is None
    assert manager.list() == []


def test_explicit_conversation_fact_is_extracted(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    stored = manager.extract_and_store("Please remember that I enjoy football")

    assert len(stored) == 1
    assert stored[0].kind == "fact"


def test_memory_update_and_delete(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    memory = manager.remember("Likes blue", kind="preference")
    assert memory is not None

    updated = manager.update(memory.id, text="Likes green", importance=0.9)
    assert updated is not None
    assert updated.text == "Likes green"

    assert manager.delete(memory.id) is True
    assert manager.list() == []


def test_memory_database_does_not_store_raw_conversation_or_images(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "memory.db"
    manager = MemoryManager(
        SQLiteMemoryRepository(db_path),
        HashingEmbeddingProvider(),
    )
    manager.remember("Prefers short answers", kind="preference")

    with sqlite3.connect(db_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        columns = {row[1] for row in connection.execute("PRAGMA table_info(memories)")}

    assert "messages" not in tables
    assert "image" not in columns
    assert "data" not in columns
