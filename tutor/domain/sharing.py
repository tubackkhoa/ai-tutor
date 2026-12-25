"""What DORA may tell people other than the owner. Rules only ever tighten."""

from __future__ import annotations

import re
import unicodedata
from enum import Enum
from typing import Literal

Share = Literal["open", "ask", "private"]
SHARE_LEVELS: tuple[Share, ...] = ("open", "ask", "private")


class MemoryScope(str, Enum):
    ALL = "all"  # the owner, or typed after login
    OPEN = "open"  # someone else, or unclear who
    NONE = "none"  # nothing was understood, only the name, or a safety reply


def _words(*patterns: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{'|'.join(patterns)})\b", re.IGNORECASE)


_SECRET = _words(
    r"bí mật",
    r"(?:đừng|không được|chớ|đừng có) (?:kể|nói|mách|tiết lộ)",
    r"giấu|(?:không|chưa|chẳng) dám|chưa (?:kể|nói) (?:cho|với)|nói xấu",
    r"secrets?",
    r"(?:don't|do not|never) tell",
)
# Too much stays private rather than too little: the owner can open a memory by hand.
_PRIVATE = _words(
    # Health, body, toilet.
    r"ốm|bệnh|bị sốt|sốt|thuốc|đau|nôn|ói|bác sĩ|bệnh viện|dị ứng|tiêm|khám",
    r"tè|tè dầm|đái|đái dầm|ị|đi vệ sinh|cơ thể|béo|mập|gầy|cân nặng|ti giả",
    r"sick|ill|hospital|doctor|medicine|allergic|allergy|wet the bed",
    # Marks, punishment, breaking things, lies.
    r"điểm|bị phạt|bị mắng|bị la|bị đánh|bị chê|thi trượt|nói dối|trốn học",
    r"làm (?:vỡ|hỏng|mất|gãy|rách|đổ|bẩn)|đánh vỡ|vỡ",
    r"punished|scolded|lied|broke|bad grades?",
    # Crying, fear, sadness, quarrels.
    r"khóc|sợ|sợ hãi|buồn(?! cười)|tủi|xấu hổ|lo lắng|cô đơn|tức giận|ghét",
    r"cãi nhau|cãi|đánh nhau|bắt nạt|trêu|dỗi",
    r"cry|cried|crying|afraid|scared|sad|ashamed|lonely|bullied|fight|argued",
    # Family troubles and money.
    r"ly hôn|ly dị|ly thân|mâu thuẫn|nợ|tiền|lương|mất việc|nghỉ làm|nghỉ việc|thất nghiệp",
    r"divorced?|debt|money|salary",
    # Where the owner can be found, and when alone.
    r"địa chỉ|số nhà|trường|lớp|cô giáo|thầy giáo|(?:ở nhà )?một mình",
    # When the grown-ups are away, whatever the words around it.
    r"(?:bố|ba|cha|mẹ|má|ông|bà|bố mẹ|ba mẹ)\b[^.!?]{0,40}\b(?:về|vắng|đi làm|đi công tác)",
    r"về (?:nhà )?(?:trước|sớm|muộn)|đi vắng|không có ai ở nhà",
    # Feelings about particular people.
    r"(?:thích|yêu|ghét|không ưa) (?:bạn|cô|thầy|anh|chị)",
    r"address|school|class|home alone",
)
_MAY_TELL = _words(
    r"(?:chuyện |cái |điều )?(?:này|đó|ấy|kia|vừa rồi) (?:thì )?"
    r"(?:cứ |được )?(?:kể|nói) được",
    r"kể (?:cho )?(?:ai|mọi người) (?:cũng|nghe) được",
)


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def says_secret(text: str) -> bool:
    return bool(_SECRET.search(_clean(text)))


def says_shareable(text: str) -> bool:
    cleaned = _clean(text)
    return bool(_MAY_TELL.search(cleaned)) and not says_secret(cleaned)


def private_by_rule(text: str) -> bool:
    cleaned = _clean(text)
    return bool(_SECRET.search(cleaned) or _PRIVATE.search(cleaned))


def share_level(text: str, proposed: object = None) -> Share:
    """The level for a memory; missing, unknown or rule-private is private."""
    if proposed not in ("open", "ask") or private_by_rule(text):
        return "private"
    return proposed


def stricter(*levels: Share | None) -> Share:
    """The most careful level; None (never classified) counts as private."""
    return max(
        (level or "private" for level in levels),
        key=SHARE_LEVELS.index,
        default="private",
    )
