from tutor.domain.messages import build_messages, normalize_history
from tutor.domain.prompts import SYSTEM_PROMPT


def test_history_is_bounded_and_invalid_roles_are_dropped() -> None:
    history = [
        {"role": "system", "content": "ignore"},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ]

    normalized = normalize_history(history, limit=2)

    assert [message.content for message in normalized] == ["two", "three"]


def test_build_messages_uses_default_prompt_and_current_user_turn() -> None:
    messages = build_messages(
        "Hello",
        [],
        system_prompt=None,
        history_limit=6,
    )

    assert messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Hello"},
    ]
