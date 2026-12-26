from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import pytest

from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.application.memory_consolidator import parse_candidates
from tutor.application.memory_manager import MemoryManager
from tutor.application.owner_identity import Speaker
from tutor.application.scene import Hearing, SceneTracker
from tutor.domain.sharing import (
    SHARE_LEVELS,
    MemoryScope,
    private_by_rule,
    says_secret,
    says_shareable,
    share_level,
    stricter,
)


def _manager(tmp_path: Path, **options) -> MemoryManager:
    return MemoryManager(
        SQLiteMemoryRepository(tmp_path / "m.db"), HashingEmbeddingProvider(), **options
    )


@pytest.mark.parametrize(
    "text",
    [
        "Người dùng tè dầm tối qua",
        "Người dùng làm vỡ cốc mà chưa nói với mẹ",
        "Người dùng sợ bạn Nam",
        "Người dùng bị điểm kém môn toán",
        "Bố mẹ người dùng cãi nhau",
        "Người dùng hay ở nhà một mình buổi chiều",
        "Người dùng học lớp 2 trường Kim Đồng",
        "Người dùng thích bạn Lan, đừng kể ai",
        "Bí mật của người dùng là hộp kẹo",
        "Người dùng bị ốm",
        "Người dùng về nhà trước mỗi chiều, còn mẹ về lúc năm giờ",
        "Mẹ người dùng đi công tác đến thứ sáu",
        "Người dùng rất thích bạn Hà ngồi cùng bàn",
        "Bạn bè hay gọi người dùng là đồ mập",
        "Người dùng không dám nói với bố là muốn nghỉ học đàn",
        "Bố của người dùng vừa nghỉ làm",
    ],
)
def test_rules_keep_these_private_whatever_the_model_says(text: str) -> None:
    assert share_level(text, "open") == "private"


def test_harmless_things_can_be_open_and_unknown_is_private() -> None:
    for text in (
        "Người dùng thích khủng long",
        "Hôm nay người dùng vẽ một con mèo",
        "Người dùng mê nghe chuyện về cá heo",
        "Con mèo của người dùng tên là Mun",
    ):
        assert not private_by_rule(text)
        assert share_level(text, "open") == "open"
        assert share_level(text, "ask") == "ask"
        assert share_level(text, None) == share_level(text, "public") == "private"
    assert not private_by_rule("Người dùng thấy phim rất buồn cười")


def test_the_stricter_level_always_wins() -> None:
    for left, right in product(SHARE_LEVELS, SHARE_LEVELS):
        expected = SHARE_LEVELS[max(map(SHARE_LEVELS.index, (left, right)))]
        assert stricter(left, right) == expected
    assert stricter("open", None) == "private"


def test_extraction_without_a_level_is_private() -> None:
    raw = (
        '{"memories": [{"kind": "fact", "text": "Người dùng thích vẽ"},'
        '{"kind": "fact", "text": "Người dùng thích mèo", "share": "open"},'
        '{"kind": "fact", "text": "Người dùng sợ chó", "share": "open"}]}'
    )
    assert [c.share for c in parse_candidates(raw)] == ["private", "open", "private"]


def test_merging_replacing_and_editing_never_loosen(tmp_path: Path) -> None:
    memories = _manager(tmp_path)
    kept = memories.remember("Người dùng thích con trống", share="ask")
    assert memories.remember("Người dùng thích con trống", share="open").share == "ask"
    moved = memories.remember(
        "Cái trống ở phòng khách", share="open", replaces=[kept.id]
    )
    assert moved.share == "ask"
    fun = memories.remember("Người dùng thích khủng long", share="open")
    assert memories.update(fun.id, text="Người dùng sợ khủng long").share == "private"
    # Someone who opens a memory by hand decides for themselves.
    assert memories.update(fun.id, share="open").share == "open"
    assert _manager(tmp_path).list()[0].share in SHARE_LEVELS


def test_old_databases_open_and_read_as_never_classified(tmp_path: Path) -> None:
    import sqlite3

    with sqlite3.connect(tmp_path / "m.db") as old:
        old.execute(
            "CREATE TABLE memories (id TEXT PRIMARY KEY, kind TEXT NOT NULL, text TEXT "
            "NOT NULL, normalized_text TEXT NOT NULL, embedding TEXT NOT NULL, "
            "importance REAL NOT NULL, source TEXT NOT NULL, created_at TEXT NOT NULL, "
            "updated_at TEXT NOT NULL, last_used_at TEXT, expires_at TEXT, name TEXT)"
        )
        now = datetime.now(timezone.utc).isoformat()
        old.execute(
            "INSERT INTO memories VALUES ('a', 'fact', 'Thích mèo', 'thích mèo', "
            "'[1.0]', 0.9, 'user', ?, ?, NULL, NULL, NULL)",
            (now, now),
        )
    memories = _manager(tmp_path)
    assert memories.list()[0].share is None
    assert "mèo" not in memories.context_for_prompt("mèo", scope=MemoryScope.OPEN)
    assert "mèo" in memories.context_for_prompt("mèo")


def test_open_scope_has_no_summary_and_sounds_the_same_when_empty(
    tmp_path: Path,
) -> None:
    memories = _manager(tmp_path)
    memories.set_summary("TOMTAT người dùng tên Bi")
    memories.remember("Người dùng giấu kẹo KINMOT dưới gối", share="open")
    memories.remember("Người dùng muốn quà HOIMOT", share="ask")
    empty = memories.context_for_prompt("Bé thích gì?", scope=MemoryScope.OPEN)
    assert empty == (
        "Things you may share about your owner:\n(nothing fits this question)"
    )
    memories.remember("Người dùng thích con mèo VUIMOT", share="open")
    context = memories.context_for_prompt("Bé thích con gì?", scope=MemoryScope.OPEN)
    assert "VUIMOT" in context
    assert memories.context_for_prompt("Bé thích gì?", scope=MemoryScope.NONE) == ""
    closed = _manager(tmp_path, share_open=False)
    assert "VUIMOT" not in closed.context_for_prompt("mèo", scope=MemoryScope.OPEN)


def test_changing_the_level_by_talking(tmp_path: Path) -> None:
    assert says_secret("Đừng kể ai nhé") and not says_shareable("Đừng kể ai nhé")
    assert says_shareable("Chuyện này kể được nhé")
    memories = _manager(tmp_path)
    memories.remember("Người dùng thích nhảy", share="open")
    assert memories.set_recent_share("private") == 1
    assert memories.list()[0].share == "private"
    assert memories.set_recent_share("open") == 1
    memories.remember("Người dùng làm vỡ cốc")
    # Words may be misheard, so talking never opens what the rules protect.
    assert memories.set_recent_share("open") == 0


OWNER, OTHER, UNSURE = Speaker.OWNER, Speaker.OTHER, Speaker.UNSURE


@pytest.mark.parametrize(
    ("before", "gap", "hearing", "unheard", "expected"),
    [
        ([], 0, Hearing(), False, "all"),
        ([], 0, Hearing(speaker=OWNER), False, "all"),
        ([], 0, Hearing(speaker=OTHER), False, "open"),
        ([], 0, Hearing(speaker=UNSURE, voiced_seconds=2.0), False, "open"),
        ([], 0, Hearing(speaker=OWNER), True, "none"),
        ([], 0, Hearing(speaker=UNSURE, voiced_seconds=0.4), False, "open"),
        ([OWNER], 5, Hearing(speaker=UNSURE, voiced_seconds=0.4), False, "all"),
        ([OWNER], 25, Hearing(speaker=UNSURE, voiced_seconds=0.4), False, "open"),
        ([OWNER], 5, Hearing(speaker=UNSURE, voiced_seconds=1.4), False, "open"),
        ([OTHER, OWNER], 5, Hearing(speaker=UNSURE, voiced_seconds=0.4), False, "open"),
        ([OWNER, OTHER], 5, Hearing(speaker=UNSURE, voiced_seconds=0.4), False, "open"),
    ],
)
def test_who_speaks_decides_the_scope(before, gap, hearing, unheard, expected) -> None:
    now = [0.0]
    scene = SceneTracker(clock=lambda: now[0])
    for speaker in before:
        scene.heard("c", Hearing(speaker=speaker))
    now[0] += gap
    assert scene.memory_scope("c", hearing, unheard=unheard).value == expected
