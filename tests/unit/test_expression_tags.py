import json
from pathlib import Path

import pytest

from tutor.application.expression_tags import ExpressionTagFilter
from tutor.domain.expression import (
    EXPRESSION_IDS,
    FACE_PROMPT,
    FROM_SCREEN_EXPRESSION,
    MODEL_EXPRESSIONS,
    SAFETY_EXPRESSIONS,
    ExpressionCue,
)

ALLOWED = frozenset(MODEL_EXPRESSIONS)
LIBRARY = Path(__file__).parents[2] / "static/data/expressions.json"


def _run(text: str, size: int, **options) -> tuple[str, list[ExpressionCue]]:
    tags = ExpressionTagFilter(ALLOWED, **options)
    parts = []
    for start in range(0, len(text), size):
        parts += tags.feed(text[start : start + size])
    parts += tags.flush()
    clean = "".join(part for part in parts if isinstance(part, str))
    return clean, [part for part in parts if isinstance(part, ExpressionCue)]


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 500])
@pytest.mark.parametrize(
    ("text", "clean", "cues"),
    [
        (
            "[[FACE:curious:2]] Ồ, con gì đây? [[FACE:happy:3]] Khủng long!",
            "Ồ, con gì đây? Khủng long!",
            [ExpressionCue("curious", 2), ExpressionCue("happy", 3)],
        ),
        ("[[face:Happy]] Vui quá", "Vui quá", [ExpressionCue("happy", 2)]),
        # The model forgets "FACE:" now and then.
        (
            "[[curious:2]] Ồ, con gì đây? [[happy:2]] Khủng long!",
            "Ồ, con gì đây? Khủng long!",
            [ExpressionCue("curious", 2), ExpressionCue("happy", 2)],
        ),
        ("[[ happy : 3 ]] Vui", "Vui", [ExpressionCue("happy", 3)]),
        ("[[Smile]] Chào", "Chào", [ExpressionCue("smile", 2)]),
        ("[[vui vẻ:2]] Chào", " Chào", []),
        ("Chào [[hap", "Chào ", []),
        ("Bảng [[a, b], [c, d]] nhé", "Bảng [[a, b], [c, d]] nhé", []),
        ("Hết [", "Hết [", []),
        ("[[FACE:angry:2]] Chào", "Chào", []),
        ("[[FACE:obedient:2]] Chào", "Chào", []),
        ("[[FACE:happy:9]] Chào", " Chào", []),
        ("Chào [[FACE:hap", "Chào ", []),
        ("Mảng a[[0]] và [x]", "Mảng a[[0]] và [x]", []),
        ("Chào bạn[[FACE:smile:1]]", "Chào bạn", [ExpressionCue("smile", 1)]),
    ],
)
def test_tags_never_reach_the_text(text, clean, cues, size) -> None:
    assert _run(text, size) == (clean, cues)


def test_at_most_three_cues() -> None:
    clean, cues = _run("[[FACE:happy:1]] a " * 5, 4)
    assert "FACE" not in clean and len(cues) == 3


def test_an_unclosed_tag_does_not_swallow_the_reply() -> None:
    clean, _ = _run("Chào [[FACE:" + "x" * 60 + " bạn", 3)
    assert "FACE" not in clean and clean.endswith("bạn")


def test_the_prompt_names_every_expression_the_model_may_choose() -> None:
    assert len(EXPRESSION_IDS) == 31
    assert all(f"{name} (" in FACE_PROMPT for name in MODEL_EXPRESSIONS)
    assert "obedient" not in FACE_PROMPT
    assert set(FROM_SCREEN_EXPRESSION.values()) | SAFETY_EXPRESSIONS <= ALLOWED


@pytest.mark.skipif(not LIBRARY.exists(), reason="drawn by the browser face module")
def test_browser_and_server_know_the_same_expressions() -> None:
    library = json.loads(LIBRARY.read_text(encoding="utf-8"))
    assert set(library["expressions"]) == EXPRESSION_IDS
