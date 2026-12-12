import pytest
from pydantic import ValidationError

from tutor.contracts.ws_turn import (
    MAX_HISTORY_CONTENT_CHARS,
    MAX_HISTORY_MESSAGES,
    MAX_RAW_HISTORY_MESSAGES,
    TurnConfig,
)


def _history(count: int) -> list[dict[str, str]]:
    return [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"m{index}"}
        for index in range(count)
    ]


def test_long_history_keeps_most_recent_messages() -> None:
    config = TurnConfig.model_validate(
        {"input_mode": "text", "text": "hello", "history": _history(30)}
    )

    assert len(config.history) == MAX_HISTORY_MESSAGES
    assert config.history[0].content == "m10"
    assert config.history[-1].content == "m29"


def test_oversized_history_payload_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TurnConfig.model_validate(
            {
                "input_mode": "text",
                "text": "hello",
                "history": _history(MAX_RAW_HISTORY_MESSAGES + 1),
            }
        )


def test_very_long_past_reply_is_trimmed_not_rejected() -> None:
    long_reply = "Once upon a time. " * 2_000
    config = TurnConfig.model_validate(
        {
            "input_mode": "text",
            "text": "And then?",
            "history": [
                {"role": "user", "content": "Tell me a long story"},
                {"role": "assistant", "content": long_reply},
            ],
        }
    )

    assert config.history[-1].content == long_reply[:MAX_HISTORY_CONTENT_CHARS]
