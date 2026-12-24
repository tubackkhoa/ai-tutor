import sqlite3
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


def test_keyword_match_outranks_unrelated_memories(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("The user has a cat named Mimi", kind="fact")
    manager.remember("The user likes football", kind="preference")
    manager.remember("The user is learning fractions", kind="fact")

    results = manager.search("How is Mimi doing?", limit=2)

    assert results[0].text == "The user has a cat named Mimi"


def test_temporal_question_recalls_recent_episode(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("The user likes football", kind="preference")
    manager.remember(
        "Practised English greetings and found the th sound hard",
        kind="episode",
        importance=0.5,
    )

    results = manager.search("What did we do last time?", limit=2)

    assert any(memory.kind == "episode" for memory in results)


def test_summary_is_single_and_always_in_context(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("The user likes dinosaurs", kind="preference")

    first = manager.set_summary("Tu is 8 and loves dinosaurs.")
    second = manager.set_summary("Tu is 8, loves dinosaurs and is learning English.")

    summaries = [m for m in manager.list() if m.kind == "summary"]
    assert first is not None and second is not None
    assert len(summaries) == 1
    assert summaries[0].text.startswith("Tu is 8, loves dinosaurs")
    assert summaries[0].id == first.id

    context = manager.context_for_prompt("unrelated question about volcanoes")
    assert "learning English" in context
    # The summary is context, never a ranked search hit.
    assert all(m.kind != "summary" for m in manager.search("dinosaurs"))


def test_sensitive_summary_is_rejected(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    assert manager.set_summary("Tu's email is tu@example.com") is None
    assert manager.summary() is None


def test_changes_since_summary_counts_new_memories(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("The user likes dinosaurs", kind="preference")
    assert manager.changes_since_summary() == 1

    manager.set_summary("Tu loves dinosaurs.")
    assert manager.changes_since_summary() == 0

    manager.remember("The user has a cat named Mimi", kind="fact")
    assert manager.changes_since_summary() == 1


def test_search_without_touch_does_not_write(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("The user likes dinosaurs", kind="preference")

    results = manager.search("dinosaurs", touch=False)

    assert results and results[0].last_used_at is None
    assert manager.list()[0].last_used_at is None


def test_expired_episode_is_not_recalled(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember(
        "Practised counting to twenty",
        kind="episode",
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    )

    assert manager.search("What did we practise last time?") == []


def test_recall_survives_a_misheard_tone(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("Chìa khóa xe ở trong ngăn kéo", kind="object")
    manager.remember("Người dùng thích bóng đá", kind="preference")

    results = manager.search("chia khoá xe đâu rồi", limit=1)

    assert results[0].kind == "object"


def test_recall_follows_shared_entities(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("Bạn Lan học cùng lớp", entities=("Lan",))
    manager.remember("Sinh nhật nhận một cây đàn", entities=("lan", "đàn"))
    manager.remember("Người dùng thích bóng đá", kind="preference")

    texts = [memory.text for memory in manager.search("kể về Lan", limit=2)]

    assert "Sinh nhật nhận một cây đàn" in texts


def test_recall_by_day_and_upcoming_events(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    now = datetime.now(timezone.utc)
    manager.remember("Đi sở thú", kind="event", event_at=now - timedelta(days=1))
    manager.remember("Có tiết bơi", kind="event", event_at=now + timedelta(hours=2))
    for index in range(4):
        manager.remember(f"Chuyện số {index} rất khác nhau {index * 7}")

    assert "Đi sở thú" in [m.text for m in manager.search("hôm qua mình làm gì")]
    assert "Có tiết bơi" in manager.context_for_prompt("chào bạn")


def test_vietnamese_remember_commands(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    stored = manager.extract_and_store("Nhớ giúp mình là kính ở trên tủ lạnh nhé")
    assert stored[0].text == "kính ở trên tủ lạnh nhé"
    for text in (
        "Bạn có nhớ giúp mình để kính ở đâu không?",
        "Con nhớ mẹ quá",
        "Nhớ là mình để kính ở đâu không",
    ):
        assert manager.extract_and_store(text) == []


def test_older_database_gains_new_columns(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE memories (id TEXT PRIMARY KEY, kind TEXT, text TEXT, "
            "normalized_text TEXT, embedding TEXT, importance REAL, source TEXT, "
            "created_at TEXT, updated_at TEXT, last_used_at TEXT, expires_at TEXT)"
        )
        connection.execute(
            "INSERT INTO memories VALUES ('a', 'fact', 'Có mèo tên Mimi', "
            "'có mèo tên mimi', '[]', 0.7, 'user', '2026-01-01T00:00:00+00:00', "
            "'2026-01-01T00:00:00+00:00', NULL, NULL)"
        )

    memory = _manager(tmp_path).search("Mimi")[0]

    assert memory.text == "Có mèo tên Mimi"
    assert memory.entities == () and memory.event_at is None
