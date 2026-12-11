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
