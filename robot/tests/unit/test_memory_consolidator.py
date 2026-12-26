import asyncio
import json
from pathlib import Path

from tests.fakes import FakeLLM
from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.application.memory_consolidator import (
    MemoryConsolidator,
    parse_candidates,
    parse_summary,
)
from tutor.application.memory_manager import MemoryManager


def _manager(tmp_path: Path) -> MemoryManager:
    return MemoryManager(
        SQLiteMemoryRepository(tmp_path / "memory.db"),
        HashingEmbeddingProvider(),
    )


def _reply(memories: list[dict[str, object]]) -> FakeLLM:
    return FakeLLM([json.dumps({"memories": memories})])


def test_parse_candidates_validates_kind_text_and_importance() -> None:
    raw = (
        "```json\n"
        + json.dumps(
            {
                "memories": [
                    {"kind": "preference", "text": "Likes dinosaurs", "importance": 3},
                    {"kind": "summary", "text": "not retainable"},
                    {"kind": "fact", "text": ""},
                    {"kind": "episode", "text": "Practised counting", "name": "x"},
                    {"kind": "fact", "text": "a", "importance": 0.5},
                    "junk",
                ]
            }
        )
        + "\n```"
    )

    candidates = parse_candidates(raw)

    assert [c.kind for c in candidates] == ["preference", "episode"]
    assert candidates[0].importance <= 0.85
    assert candidates[1].importance <= 0.6


def test_parse_candidates_tolerates_malformed_output() -> None:
    assert parse_candidates("I could not find anything") == []
    assert parse_candidates('{"memories": "nope"}') == []
    assert parse_summary("no json here") is None
    assert parse_summary('{"summary": "  Tu loves dinosaurs.  "}') == (
        "Tu loves dinosaurs."
    )


def test_retain_stores_filtered_memories_without_name(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    model = _reply(
        [
            {"kind": "preference", "text": "The user loves dinosaurs"},
            {"kind": "fact", "text": "The user's email is tu@example.com"},
            {"kind": "episode", "text": "DORA told a story about a T-rex"},
        ]
    )
    consolidator = MemoryConsolidator(manager, model, reflect_every=100)

    stored = asyncio.run(
        consolidator.retain("I really love dinosaurs!", "Me too! Here is a story.")
    )

    texts = sorted(memory.text for memory in manager.list())
    assert len(stored) == 2
    assert texts == ["DORA told a story about a T-rex", "The user loves dinosaurs"]
    assert all(memory.name is None for memory in manager.list())
    assert all(memory.source == "retain" for memory in manager.list())
    episode = next(m for m in manager.list() if m.kind == "episode")
    assert episode.expires_at is not None
    # The prompt carries the exchange and the "already known" block.
    prompt = model.messages[-1]["content"]
    assert "I really love dinosaurs!" in prompt
    assert "Already known" in prompt


def test_retain_skips_reply_when_not_shared(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    model = _reply([])
    consolidator = MemoryConsolidator(manager, model)

    asyncio.run(consolidator.retain("What is in this picture of my room?", None))

    assert "DORA replied" not in model.messages[-1]["content"]
    assert manager.list() == []


def test_retain_triggers_reflection_after_enough_changes(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("The user is 8 years old", kind="profile")

    class ScriptedLLM(FakeLLM):
        async def stream(self, messages):
            self.messages = list(messages)
            system = messages[0]["content"]
            if "consolidate" in system:
                yield json.dumps({"summary": "Tu is 8 and loves dinosaurs."})
            else:
                yield json.dumps(
                    {"memories": [{"kind": "preference", "text": "Loves dinosaurs"}]}
                )

    consolidator = MemoryConsolidator(manager, ScriptedLLM([]), reflect_every=2)
    asyncio.run(consolidator.retain("I love dinosaurs so much", "Great!"))

    summary = manager.summary()
    assert summary is not None
    assert summary.text == "Tu is 8 and loves dinosaurs."
    assert summary.source == "reflection"


def test_provider_failure_never_raises(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    class BrokenLLM(FakeLLM):
        async def stream(self, messages):
            raise RuntimeError("provider down")
            yield ""  # pragma: no cover

    consolidator = MemoryConsolidator(manager, BrokenLLM([]))

    async def run() -> None:
        consolidator.schedule_retain("I love dinosaurs so much", "Great!")
        await consolidator.drain()

    asyncio.run(run())
    assert manager.list() == []


def test_disabled_consolidator_does_nothing(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    consolidator = MemoryConsolidator(manager, None)

    async def run() -> None:
        consolidator.schedule_retain("I love dinosaurs so much", "Great!")
        await consolidator.drain()
        assert await consolidator.reflect() is None

    asyncio.run(run())
    assert consolidator.enabled is False
    assert manager.list() == []


def test_short_turns_are_not_sent_to_the_model(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    model = _reply([{"kind": "preference", "text": "Says hi"}])
    consolidator = MemoryConsolidator(manager, model)

    asyncio.run(consolidator.retain("Hi", "Hello!"))

    assert model.messages == []
    assert manager.list() == []


def test_moved_object_replaces_the_old_place(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("Chìa khóa ở trong ngăn kéo", kind="object")
    manager.remember("Người dùng thích chìa khóa cổ", kind="preference")
    known = [memory.text for memory in manager.related("chìa khóa")]
    old = f"M{known.index('Chìa khóa ở trong ngăn kéo') + 1}"
    model = _reply(
        [
            {
                "kind": "object",
                "text": "Chìa khóa ở trên bàn học",
                "entities": ["chìa khóa", "bàn học"],
                "event_at": "not a date",
                "replaces": [old, "M99", 3],
            }
        ]
    )

    asyncio.run(
        MemoryConsolidator(manager, model).retain("chìa khóa giờ để trên bàn học", None)
    )

    stored = {memory.text: memory for memory in manager.list()}
    assert set(stored) == {"Chìa khóa ở trên bàn học", "Người dùng thích chìa khóa cổ"}
    assert stored["Chìa khóa ở trên bàn học"].entities == ("chìa khóa", "bàn học")
    assert f"[{old}] Chìa khóa ở trong ngăn kéo" in model.messages[-1]["content"]


def test_forget_only_removes_memories_the_model_was_shown(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.remember("Người dùng thích bóng đá", kind="preference")
    model = FakeLLM([json.dumps({"memories": [], "forget": ["M1", "M7"]})])

    asyncio.run(
        MemoryConsolidator(manager, model).retain("quên chuyện bóng đá đi nhé", None)
    )

    assert manager.list() == []
