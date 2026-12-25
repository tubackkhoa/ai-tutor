import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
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


def test_named_memories_can_be_filtered_and_deleted_by_name(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("Likes blue", name="profile")
    manager.remember("Likes green", name="favorite-colors")

    named = manager.list(name="PROFILE")

    assert len(named) == 1
    assert named[0].name == "profile"
    assert manager.delete_by_name("profile") == 1
    assert manager.list(name="profile") == []
    assert len(manager.list()) == 1


def test_memory_compaction_removes_expired_duplicates_and_over_limit(
    tmp_path: Path,
) -> None:
    repository = SQLiteMemoryRepository(tmp_path / "memory.db")
    manager = MemoryManager(
        repository,
        HashingEmbeddingProvider(),
        max_items=100,
    )
    expired = manager.remember(
        "Expired fact",
        name="old",
        expires_at=datetime.now(timezone.utc) - timedelta(days=1),
    )
    assert expired is not None
    original = manager.remember("Likes blue", name="profile", importance=0.9)
    assert original is not None
    repository.save_memory(replace(original, id="duplicate"))
    manager.remember("Likes math", name="learning", importance=0.8)
    manager.remember("Likes science", name="learning", importance=0.7)

    result = MemoryManager(
        repository,
        HashingEmbeddingProvider(),
        max_items=2,
    ).compact()

    assert result.deleted_expired == 1
    assert result.deleted_duplicates == 1
    assert result.deleted_over_limit == 1
    assert result.remaining == 2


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


def test_existing_memory_database_is_migrated_with_name_column(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "memory.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            CREATE TABLE memories (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                normalized_text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                importance REAL NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_used_at TEXT,
                expires_at TEXT
            )
            """)

    SQLiteMemoryRepository(db_path).list_memories()

    with sqlite3.connect(db_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(memories)")}
    assert "name" in columns


def test_preference_extraction_stops_at_clause_break(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    stored = manager.extract_and_store("I love dinosaurs, tell me a story!")

    assert [memory.text for memory in stored] == ["Người dùng thích dinosaurs"]


def test_explicit_only_extraction_leaves_preferences_to_the_model(
    tmp_path: Path,
) -> None:
    manager = _manager(tmp_path)

    assert manager.extract_and_store("I love dinosaurs", explicit_only=True) == []
    stored = manager.extract_and_store("My name is An", explicit_only=True)
    assert [memory.kind for memory in stored] == ["profile"]


def test_a_new_store_can_be_read_by_several_threads_at_once(tmp_path: Path) -> None:
    for attempt in range(20):
        repository = SQLiteMemoryRepository(tmp_path / f"{attempt}.db")
        start = threading.Barrier(4)

        def read(repository=repository, start=start) -> list:
            start.wait()
            return repository.list_memories()

        with ThreadPoolExecutor(4) as pool:
            readers = [pool.submit(read) for _ in range(4)]
            assert [reader.result() for reader in readers] == [[]] * 4
