"""Tell whether the speaker is calling DORA by name. Text only, no model."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Written as one word it is surely the name. The split forms ("đô ra") can be plain
# speech, so they count only next to a calling word or alone. Tone marks are kept, so
# "đó ra", "đỡ ra", "đỗ ra" never match; "đô la" (money) is left out on purpose.
# A new spelling seen in practice goes into _SPLIT together with a test case.
_SURE = r"(?:dora|đôra|đora|nora|ora|noda)"
_SPLIT = r"(?:đô ra|đo ra|do ra|đồ ra|đô da|đô gia)"
_NAME = rf"(?:{_SURE}|{_SPLIT})"
# What the recognizer made of "DORA" in 120 synthetic clips (2026-12-25): "Nora", "Lo
# gia", "Nô na"... Right before "ơi" nothing else in Vietnamese sounds like that.
_SOUNDS_LIKE = re.compile(
    r"\b(?:(?:đ|d|n|l|r|h|nh)?(?:ora|ôra|oda|ota|oga|osa|ura)"
    r"|(?:đ|d|n|l)[oôóốồòơờ] (?:ra|rà|da|đà|gia|già|na|xa|ga)|đâu (?:ra|xa))(?= ơi\b)"
)
_CALL = r"(?:ơi|à|ạ|này|nè|đâu rồi|có đây không|có nghe không)"
_LEAD = r"(?:này|ê|a lô|alo|xin chào|chào|hey|hi|hello)"
_ONE = rf"(?:{_LEAD} )?(?:em |bạn )?{_NAME}(?: {_CALL})?"
_ONLY = re.compile(rf"^{_ONE}(?: {_ONE})*$")
_START = re.compile(
    rf"^(?:(?:{_LEAD} )?(?:em |bạn )?{_NAME} {_CALL}|{_LEAD} {_NAME}|{_SURE}) \S"
)
_END = re.compile(rf" {_NAME} (?:ơi|à|ạ|này|nè)$")


@dataclass(frozen=True, slots=True)
class NameCall:
    called: bool = False
    only_name: bool = False


def detect_name_call(text: str) -> NameCall:
    lowered = unicodedata.normalize("NFC", text).lower()
    words = " ".join(re.sub(r"[^\w\s]", " ", lowered).split())
    words = _SOUNDS_LIKE.sub("dora", words)
    if _ONLY.match(words):
        return NameCall(called=True, only_name=True)
    return NameCall(called=bool(_START.match(words) or _END.search(words)))


NAME_REPLIES = (
    "Dạ, DORA nghe ạ.",
    "Dạ, mình đây ạ.",
    "Dạ, bạn gọi DORA ạ?",
    "Dạ!",
)
NAME_CALL_GUIDANCE = (
    'The person called you by name. Start this reply with "Dạ," (or end the first '
    'sentence with "ạ"), once, then answer right away. In the rest of the reply keep '
    'your usual "mình" and "bạn".'
)
# After every other instruction, or a hesitant start pushes the "Dạ" out.
GUEST_NAME_CALL_GUIDANCE = (
    'They called you by name, so the very first word of this reply is "Dạ", even when '
    'you hesitate: "Dạ, ừm… để mình nghĩ xem nhé."'
)
