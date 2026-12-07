from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from tutor.domain.prompts import SYSTEM_PROMPT

ChatRole = Literal["user", "assistant"]
VALID_ROLES = frozenset({"user", "assistant"})


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: ChatRole
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


def normalize_history(
    history: Iterable[Mapping[str, str] | ChatMessage],
    *,
    limit: int,
) -> list[ChatMessage]:
    normalized: list[ChatMessage] = []

    for item in history:
        if isinstance(item, ChatMessage):
            role, content = item.role, item.content
        else:
            role = item.get("role")
            content = item.get("content")

        if role not in VALID_ROLES or not isinstance(content, str):
            continue

        normalized.append(
            ChatMessage(
                role=role,  # type: ignore[arg-type]
                content=content,
            )
        )

    return normalized[-limit:] if limit > 0 else []


def build_messages(
    user_text: str,
    history: Sequence[ChatMessage],
    *,
    system_prompt: str | None,
    history_limit: int,
) -> list[dict[str, str]]:
    prompt = (system_prompt or "").strip() or SYSTEM_PROMPT
    messages = [{"role": "system", "content": prompt}]
    messages.extend(
        message.as_dict() for message in normalize_history(history, limit=history_limit)
    )
    messages.append({"role": "user", "content": user_text})
    return messages
