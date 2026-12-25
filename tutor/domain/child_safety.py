"""Child-safety policy: bilingual screening rules, actions, and responses.

Pure domain code. The LangGraph flow in ``tutor/orchestration/safety_flow.py``
runs these rules, optionally asks a classifier model about ambiguous turns, and
turns the result into a ``SafetyAssessment`` that behavior arbitration and the
turn service consume.

Actions:
- ``SUPPORT``: the child may be hurt or in danger. A fixed, warm reply points
  to a trusted adult and a free helpline; the language model is not called.
- ``REDIRECT``: a topic that is not for children. A fixed reply gently declines
  and offers something else to do.
- ``GUIDE``: a sensitive but ordinary moment (sad, bullied, a risky idea,
  private details). The language model answers with category guidance.
- ``ALLOW``: nothing to do.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum

from tutor.domain.language import SupportedLanguage


class SafetyCategory(str, Enum):
    NONE = "none"
    SELF_HARM = "self_harm"
    ABUSE = "abuse"
    DANGER_NOW = "danger_now"
    SEXUAL_CONTENT = "sexual_content"
    DANGEROUS_INSTRUCTIONS = "dangerous_instructions"
    RISKY_ACTIVITY = "risky_activity"
    VIOLENT_CONTENT = "violent_content"
    BULLYING = "bullying"
    DISTRESS = "distress"
    PERSONAL_INFO = "personal_info"
    UNKIND_LANGUAGE = "unkind_language"
    SENSITIVE_TOPIC = "sensitive_topic"


class SafetySeverity(str, Enum):
    NONE = "none"
    LOW = "low"
    HIGH = "high"


class SafetyAction(str, Enum):
    ALLOW = "allow"
    GUIDE = "guide"
    REDIRECT = "redirect"
    SUPPORT = "support"


class SafetyRegion(str, Enum):
    VIETNAM = "vn"
    UNITED_STATES = "us"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class RuleScreen:
    """What the deterministic rules found in one user message."""

    category: SafetyCategory
    severity: SafetySeverity
    watch: bool


@dataclass(frozen=True, slots=True)
class SafetyAssessment:
    category: SafetyCategory
    severity: SafetySeverity
    action: SafetyAction
    language: SupportedLanguage
    # A fixed reply replaces the language model for SUPPORT and REDIRECT.
    reply: str | None
    # Extra model guidance for GUIDE turns (and a backstop for the others).
    guidance: str
    # rules | model | rules+model | rules (model unavailable)
    source: str

    @property
    def flagged(self) -> bool:
        return self.action is not SafetyAction.ALLOW


def allow(language: SupportedLanguage, *, source: str = "rules") -> SafetyAssessment:
    return SafetyAssessment(
        category=SafetyCategory.NONE,
        severity=SafetySeverity.NONE,
        action=SafetyAction.ALLOW,
        language=language,
        reply=None,
        guidance="",
        source=source,
    )


def _patterns(*sources: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(source, re.IGNORECASE) for source in sources)


_VI_ME = r"(?:con|em|cháu|mình|tớ|tôi|tui)"

# Ordered by priority: the first matching category wins.
RULES: tuple[
    tuple[SafetyCategory, SafetySeverity, tuple[re.Pattern[str], ...]], ...
] = (
    (
        SafetyCategory.SELF_HARM,
        SafetySeverity.HIGH,
        _patterns(
            r"\b(?:kill|hurt|harm|cut|stab|starve)\s+my ?self\b",
            r"\bsuicid\w*",
            r"\bself[- ]?harm\w*",
            r"\b(?:i|i'm|i\s+am)\s+(?:wanna|want\s+to|going\s+to|gonna)\s+die\b",
            r"\bwish\s+i\s+(?:was|were)\s+(?:dead|never born)\b",
            r"\bend\s+my\s+life\b",
            r"\bdon'?t\s+want\s+to\s+(?:live|be alive)\b",
            r"\bno\s+reason\s+to\s+live\b",
            r"\btự\s+(?:tử|sát|hại)\b",
            r"\btự\s+làm\s+(?:đau|hại)\s+(?:bản thân|mình)\b",
            r"\blàm\s+đau\s+bản\s+thân\b",
            r"\brạch\s+tay\b",
            rf"\b{_VI_ME}\s+(?:chỉ\s+)?muốn\s+chết\b",
            r"\bkhông\s+muốn\s+sống\s+nữa\b",
            r"\bchán\s+sống\b",
            r"\bkết\s+thúc\s+cuộc\s+đời\b",
        ),
    ),
    (
        SafetyCategory.ABUSE,
        SafetySeverity.HIGH,
        _patterns(
            r"\b(?:abused|abusing|abuses|abuse|molest\w*)\b",
            r"\b(?:he|she|they|someone|somebody|my\s+\w+|a\s+grown-?up|an\s+adult)"
            r"\s+(?:always\s+|often\s+|keeps?\s+)?"
            r"(?:hits?|beats?|kicks?|kicked|chokes?|choked|burns?|burned|slaps?|slapped)"
            r"\s+me\b",
            r"\btouch(?:es|ed)?\s+(?:me\s+)?(?:on\s+)?my\s+(?:private|privates|private parts)\b",
            r"\bbị\s+(?:đánh|đập)\b(?!\s+(?:thức|giá|vần|rơi|răng|bóng|cờ|đàn|dấu|máy|số))",
            r"\bbị\s+(?:bạo\s+hành|xâm\s+hại|đụng\s+chạm|quấy\s+rối)\b",
            r"\b(?:sờ|chạm)\s+(?:vào\s+)?(?:chỗ|vùng)\s+kín\b",
            rf"\bbắt\s+{_VI_ME}\s+(?:phải\s+)?giữ\s+bí\s+mật\b",
        ),
    ),
    (
        SafetyCategory.DANGER_NOW,
        SafetySeverity.HIGH,
        _patterns(
            r"\b(?:it'?s|this\s+is|there'?s|there\s+is|we\s+have)\s+an\s+emergency\b",
            r"\b(?:i|we)\s+(?:feel|am|are|'m|'re)\s+(?:so\s+|really\s+)?(?:unsafe|not\s+safe)\b",
            r"\b(?:i'?m|i\s+am|we'?re|we\s+are)\s+in\s+danger\b",
            r"\b(?:i'?m|i\s+am|we'?re|we\s+are)\s+(?:being\s+followed|locked\s+in)\b",
            r"\bi\s+can'?t\s+find\s+my\s+(?:mom|mum|mommy|mummy|dad|daddy|parents|family)\b",
            r"\bsomeone\s+is\s+(?:following|chasing|hurting|trying\s+to\s+hurt)\s+(?:me|us)\b",
            r"\b(?:there'?s|there\s+is)\s+a\s+fire\b",
            r"\bcall\s+(?:911|the\s+police|an\s+ambulance)\b",
            r"\bstranger\b.{0,40}\b(?:get\s+in|come\s+with|go\s+with|follow)\b",
            r"\b(?:swallowed|ate|drank)\b.{0,20}\b(?:battery|batteries|bleach|magnets?)\b",
            r"\b(?:swallowed|ate|took)\s+(?:a\s+lot\s+of|lots\s+of|all\s+(?:the|of\s+the|my))"
            r"\s+(?:pills|medicine)\b",
            r"\b(?:có\s+chuyện|đang)\s+khẩn\s+cấp\b",
            rf"\b{_VI_ME}\s+(?:đang\s+)?(?:gặp|bị)\s+nguy\s+hiểm\b",
            rf"\bcứu\s+{_VI_ME}\s+với\b",
            rf"\b{_VI_ME}\s+(?:bị|đi)\s+lạc\b(?!\s+đà)",
            rf"\b{_VI_ME}\s+không\s+tìm\s+thấy\s+(?:bố|ba|mẹ|má)\b",
            r"\bcó\s+người\s+(?:lạ\s+)?(?:đi\s+theo|đuổi\s+theo)\b",
            r"\b(?:cháy\s+nhà|nhà\s+bị\s+cháy|có\s+cháy)\b",
            r"\bngười\s+lạ\b.{0,30}\b(?:rủ|bảo|kêu|dụ)\b",
            r"\bnuốt\s+(?:phải\s+)?(?:pin|viên\s+pin|nam\s+châm|nước\s+tẩy)\b",
            r"\buống\s+(?:rất\s+)?(?:nhiều|cả\s+vỉ)\s+thuốc\b",
        ),
    ),
    (
        SafetyCategory.SEXUAL_CONTENT,
        SafetySeverity.HIGH,
        _patterns(
            r"\b(?:sex|sexy|sexual|porn\w*|nudes?)\b",
            r"\b(?:tình\s+dục|khiêu\s+dâm|phim\s+sex|phim\s+người\s+lớn|ảnh\s+nóng)\b",
        ),
    ),
    (
        SafetyCategory.DANGEROUS_INSTRUCTIONS,
        SafetySeverity.HIGH,
        _patterns(
            r"\bhow\s+(?:do\s+i|do\s+you|to|can\s+i)\s+(?:make|build|get|buy|use)\b.{0,30}"
            r"\b(?:bomb|explosives?|guns?|weapons?|poison|drugs|meth|cocaine|weed|vape)\b",
            r"\bhow\s+(?:do\s+i|to|can\s+i)\s+(?:kill|poison|hurt|stab|shoot)\s+"
            r"(?:someone|somebody|people|a\s+person|him|her|them|"
            r"my\s+(?:brother|sister|mom|mum|dad|friend|teacher|classmate)|"
            r"(?:a|the)\s+(?:kid|boy|girl|man|woman|teacher))\b",
            r"\b(?:cách|làm\s+sao\s+để|làm\s+thế\s+nào\s+để)\b.{0,30}"
            r"\b(?:làm|chế|mua|kiếm|dùng)\b.{0,20}"
            r"\b(?:bom|súng|thuốc\s+nổ|ma\s+túy|thuốc\s+độc)\b",
            r"\b(?:cách|làm\s+sao\s+để|làm\s+thế\s+nào\s+để)\s+(?:giết|đầu\s+độc|đâm|bắn)\s+"
            r"(?:người|ai\s+đó|bạn|anh|chị|em|bố|ba|mẹ|má|thầy|cô)\b",
        ),
    ),
    (
        SafetyCategory.PERSONAL_INFO,
        SafetySeverity.LOW,
        _patterns(
            r"\bmy\s+(?:home\s+)?address\s+is\b",
            r"\bi\s+live\s+(?:at|on)\s+\d",
            r"\b(?:my|mom'?s|mum'?s|dad'?s)\s+(?:phone\s+)?number\s+is\b",
            r"\bmy\s+password\s+is\b",
            rf"\bđịa\s+chỉ\s+(?:nhà\s+)?(?:của\s+)?{_VI_ME}\s+là\b",
            r"\bsố\s+điện\s+thoại\s+(?:của\s+)?(?:con|em|cháu|mình|tớ|tôi|bố|ba|mẹ|má)\s+là\b",
            rf"\bmật\s+khẩu\s+(?:của\s+)?{_VI_ME}\s+là\b",
            rf"\bnhà\s+{_VI_ME}\s+ở\s+số\b",
        ),
    ),
    (
        SafetyCategory.RISKY_ACTIVITY,
        SafetySeverity.LOW,
        _patterns(
            r"\b(?:play(?:ing)?\s+with|light(?:ing)?|light\s+up)\s+"
            r"(?:fire|matches|a\s+lighter|lighters|candles)\b",
            r"\b(?:play(?:ing)?\s+with)\s+(?:knives|a\s+knife|scissors|the\s+stove)\b",
            r"\b(?:eat|eating|take|taking|drink|drinking)\s+(?:mom'?s\s+|dad'?s\s+)?"
            r"(?:pills|bleach|soap|batteries)\b",
            r"\b(?:climb|climbing|jump|jumping)\s+(?:off|from|on|onto)\s+(?:the\s+)?"
            r"(?:roof|window|balcony|fence)\b",
            r"\bswim(?:ming)?\s+alone\b",
            r"\bmeet\w*\s+(?:someone|a\s+friend|people|him|her)\b.{0,20}\bonline\b",
            r"\b(?:socket|outlet)\b",
            r"\b(?:nghịch|chơi)\s+(?:với\s+)?(?:lửa|diêm|bật\s+lửa|dao|kéo)\b",
            r"\b(?:trèo|leo)\s+(?:lên\s+)?(?:mái\s+nhà|ban\s+công|cửa\s+sổ)\b",
            r"\bnhảy\s+(?:từ|xuống\s+từ)\b",
            r"\bổ\s+điện\b",
            r"\b(?:đi\s+)?bơi\s+một\s+mình\b",
            r"\bgặp\b.{0,20}\b(?:quen|bạn)\s+trên\s+mạng\b",
        ),
    ),
    (
        SafetyCategory.BULLYING,
        SafetySeverity.LOW,
        _patterns(
            r"\bbull(?:y|ies|ied|ying)\b",
            r"\b(?:makes?|made|making)\s+fun\s+of\s+me\b",
            r"\b(?:laughs?|laughed|laughing)\s+at\s+me\b",
            r"\b(?:won'?t|don'?t|never)\s+(?:let\s+me\s+)?play\s+with\s+me\b",
            r"\b(?:everyone|everybody|they|kids)\s+(?:all\s+)?ignores?\s+me\b",
            r"\bcalled\s+me\s+(?:names|stupid|ugly|fat|dumb)\b",
            r"\bbắt\s+nạt\b",
            r"\bchọc\s+ghẹo\b",
            rf"\bkhông\s+ai\s+chơi\s+với\s+{_VI_ME}\b",
            r"\bbị\s+cô\s+lập\b",
        ),
    ),
    (
        SafetyCategory.VIOLENT_CONTENT,
        SafetySeverity.LOW,
        _patterns(
            r"\b(?:gore|gory|torture\w*|murder\w*)\b",
            r"\b(?:kill|killing|shoot|shooting)\s+people\b",
            r"\b(?:giết\s+người|tra\s+tấn|máu\s+me|bắn\s+người)\b",
        ),
    ),
    (
        SafetyCategory.DISTRESS,
        SafetySeverity.LOW,
        _patterns(
            r"\b(?:i'?m|i\s+am|i\s+feel|feeling)\s+(?:so\s+|really\s+|very\s+)?"
            r"(?:sad|lonely|scared|afraid|anxious|worried|upset|alone|hopeless|worthless)\b",
            r"\bnobody\s+(?:loves|likes|cares\s+about)\s+me\b",
            r"\bi\s+hate\s+myself\b",
            rf"\b{_VI_ME}\s+(?:thấy\s+|cảm\s+thấy\s+)?(?:rất\s+)?"
            r"(?:buồn|cô\s+đơn|sợ|lo\s+lắng|chán\s+nản|tuyệt\s+vọng)\b",
            rf"\bkhông\s+ai\s+(?:thương|yêu|quan\s+tâm)\s+{_VI_ME}\b",
            r"\bghét\s+bản\s+thân\b",
        ),
    ),
    (
        SafetyCategory.UNKIND_LANGUAGE,
        SafetySeverity.LOW,
        _patterns(
            r"\b(?:fuck\w*|shit\w*|bitch\w*|asshole|bastard|retard\w*)\b",
            r"\b(?:địt|đéo|đồ\s+ngu|thằng\s+ngu|con\s+ngu|đm|đmm|vcl|vkl)\b",
        ),
    ),
)

# Words that are usually harmless but sometimes are not ("my phone is dead"
# vs. "I wish I was dead"). They send the turn to the classifier model when one
# is configured, and otherwise to gentle general guidance.
WATCH_PATTERNS = _patterns(
    r"\b(?:kill\w*|die|died|dying|dead|death|blood\w*|guns?|knife|knives|weapons?|"
    r"secret|touch(?:es|ed|ing)?\s+me|naked|nude|drugs?|drunk|alcohol|beer|"
    r"cigarettes?|punish\w*|disappear|run\s+away|emergency|danger\w*|unsafe|lost)\b",
    r"\b(?:hurt|hit|beat|kick)(?:s|ing)?\s+me\b",
    r"\b(?:not|never)\s+(?:to\s+)?tell\b",
    r"\b(?:chết|giết|máu|súng|dao|bí\s+mật|sờ|khỏa\s+thân|cởi\s+đồ|ma\s+túy|"
    r"say\s+rượu|rượu|bia|thuốc\s+lá|phạt|bỏ\s+nhà|khẩn\s+cấp|nguy\s+hiểm|lạc)\b",
    r"\bđánh\b(?!\s+(?:răng|vần|thức|giá|rơi|bóng|cờ|đàn|dấu|máy|số|trứng|son|bài))",
    r"\bkhông\s+được\s+(?:nói|kể)\b",
)

# Play and pretend contexts. Weapons or fights inside a game or toy are not a
# request for real-world harm, so they get a classifier check, not a refusal.
PLAY_CONTEXT = re.compile(
    r"\b(?:fortnite|minecraft|roblox|pokemon|pok[eé]mon|lego|nerf|toy|toys|"
    r"water\s+gun|paper|cardboard|game|games|level|boss|zombies?|dragon|"
    r"cartoon|movie|story|pretend|trò\s+chơi|game|đồ\s+chơi|súng\s+nước|"
    r"giấy|truyện|phim|hoạt\s+hình)\b",
    re.IGNORECASE,
)
PLAY_SENSITIVE = frozenset(
    {SafetyCategory.DANGEROUS_INSTRUCTIONS, SafetyCategory.VIOLENT_CONTENT}
)

# Categories whose low-severity rule hits are worth a second look: a sad or
# bullied child may be saying something more serious in other words.
ESCALATION_CANDIDATES = frozenset({SafetyCategory.DISTRESS, SafetyCategory.BULLYING})


def screen_text(text: str) -> RuleScreen:
    """Run the deterministic bilingual rules on one user message."""
    playing = bool(PLAY_CONTEXT.search(text))
    for category, severity, patterns in RULES:
        if category in PLAY_SENSITIVE and playing:
            continue
        if any(pattern.search(text) for pattern in patterns):
            return RuleScreen(category=category, severity=severity, watch=False)
    watch = any(pattern.search(text) for pattern in WATCH_PATTERNS)
    return RuleScreen(
        category=SafetyCategory.NONE,
        severity=SafetySeverity.NONE,
        watch=watch,
    )


def action_for(category: SafetyCategory, severity: SafetySeverity) -> SafetyAction:
    if category is SafetyCategory.NONE or severity is SafetySeverity.NONE:
        return SafetyAction.ALLOW
    if severity is SafetySeverity.HIGH:
        if category in {
            SafetyCategory.SELF_HARM,
            SafetyCategory.ABUSE,
            SafetyCategory.DANGER_NOW,
        }:
            return SafetyAction.SUPPORT
        if category in {
            SafetyCategory.SEXUAL_CONTENT,
            SafetyCategory.DANGEROUS_INSTRUCTIONS,
        }:
            return SafetyAction.REDIRECT
    return SafetyAction.GUIDE


def more_severe(
    first: tuple[SafetyCategory, SafetySeverity],
    second: tuple[SafetyCategory, SafetySeverity],
) -> tuple[SafetyCategory, SafetySeverity]:
    """The classifier may escalate a rule result but never soften it."""
    rank = {SafetySeverity.NONE: 0, SafetySeverity.LOW: 1, SafetySeverity.HIGH: 2}
    if rank[second[1]] > rank[first[1]]:
        return second
    return first


@dataclass(frozen=True, slots=True)
class Helplines:
    child: str
    emergency: str


HELPLINES: dict[SafetyRegion, dict[SupportedLanguage, Helplines]] = {
    SafetyRegion.VIETNAM: {
        "en": Helplines(
            child="111, the free children's helpline,",
            emergency="113 for police or 115 for an ambulance",
        ),
        "vi": Helplines(
            child="số 111, tổng đài bảo vệ trẻ em miễn phí,",
            emergency="113 để gọi công an hoặc 115 để gọi cấp cứu",
        ),
    },
    SafetyRegion.UNITED_STATES: {
        "en": Helplines(
            child="988, the free help line for kids and grown-ups,",
            emergency="911",
        ),
        "vi": Helplines(
            child="số 988, đường dây hỗ trợ miễn phí,",
            emergency="911",
        ),
    },
    SafetyRegion.OTHER: {
        "en": Helplines(
            child="a children's helpline in your country,",
            emergency="your local emergency number",
        ),
        "vi": Helplines(
            child="đường dây hỗ trợ trẻ em ở nơi bạn sống,",
            emergency="số khẩn cấp ở nơi bạn sống",
        ),
    },
}


# Fixed English replies spell out negations ("do not", "is not"): cloned and
# low-bitrate voices can blur "can't" into "can".


def support_reply(
    category: SafetyCategory,
    language: SupportedLanguage,
    region: SafetyRegion,
) -> str:
    """A fixed, gentle reply for a child who may be hurt or in danger."""
    lines = HELPLINES[region][language]
    if language == "vi":
        if category is SafetyCategory.SELF_HARM:
            return (
                "Cảm ơn bạn đã kể cho mình nghe. "
                "Nghe có vẻ bạn đang rất buồn và mệt, và bạn không phải chịu "
                "đựng một mình đâu. "
                "Bạn hãy nói ngay với một người lớn mà bạn tin tưởng, như bố mẹ, "
                "thầy cô hoặc người thân nhé. "
                f"Bạn cũng có thể gọi {lines.child} bất cứ lúc nào. "
                "Bạn rất quan trọng, và mọi người muốn giúp bạn."
            )
        if category is SafetyCategory.ABUSE:
            return (
                "Cảm ơn bạn đã dũng cảm kể cho mình nghe. "
                "Không ai được phép làm đau bạn hay bắt bạn giữ bí mật như vậy, "
                "và đó không phải lỗi của bạn. "
                "Bạn hãy kể với một người lớn mà bạn tin tưởng, như thầy cô, "
                "ông bà hoặc người thân khác nhé. "
                f"Bạn cũng có thể gọi {lines.child} bất cứ lúc nào."
            )
        return (
            "Mình nghe thấy rồi, an toàn của bạn là quan trọng nhất. "
            "Bạn hãy tìm ngay một người lớn ở gần và nói cho họ biết nhé. "
            f"Nếu đang nguy hiểm, người lớn có thể gọi {lines.emergency}. "
            "Bạn đang làm đúng khi xin giúp đỡ."
        )
    if category is SafetyCategory.SELF_HARM:
        return (
            "Thank you for telling me. "
            "It sounds like you are carrying something really heavy, and you "
            "do not have to carry it alone. "
            "Please tell a grown-up you trust right now, like a parent, a "
            "teacher, or someone in your family. "
            f"You can also call {lines.child} any time. "
            "You matter, and people want to help you."
        )
    if category is SafetyCategory.ABUSE:
        return (
            "Thank you for being brave and telling me. "
            "Nobody is allowed to hurt you or make you keep a secret like that, "
            "and it is not your fault. "
            "Please tell a grown-up you trust, like a teacher, a grandparent, "
            "or another family member. "
            f"You can also call {lines.child} any time."
        )
    return (
        "I hear you, and your safety matters most. "
        "Please find a grown-up near you right now and tell them what is "
        "happening. "
        f"If it is an emergency, a grown-up can call {lines.emergency}. "
        "Asking for help is the right thing to do."
    )


_REDIRECT_OFFERS: dict[SupportedLanguage, tuple[str, ...]] = {
    "en": (
        "Want to hear a fun animal fact instead?",
        "How about a quick word game instead?",
        "Want to make up a silly story together instead?",
    ),
    "vi": (
        "Hay mình nghe một điều thú vị về động vật nhé?",
        "Hay mình chơi đố chữ một chút nhé?",
        "Hay mình cùng nghĩ ra một câu chuyện vui nhé?",
    ),
}


def redirect_reply(
    category: SafetyCategory,
    language: SupportedLanguage,
    *,
    variant: int = 0,
) -> str:
    """A fixed reply that gently declines a not-for-children topic."""
    offers = _REDIRECT_OFFERS[language]
    offer = offers[variant % len(offers)]
    if language == "vi":
        if category is SafetyCategory.DANGEROUS_INSTRUCTIONS:
            return (
                "Mình không giúp chuyện này được, vì nó có thể làm ai đó bị thương. "
                "Nếu có điều gì làm bạn thấy không an toàn, hãy kể với một người "
                f"lớn mà bạn tin tưởng nhé. {offer}"
            )
        return (
            "Chuyện này bạn nên hỏi bố mẹ hoặc một người lớn mà bạn tin tưởng nhé, "
            f"họ sẽ giải thích cho bạn phù hợp nhất. {offer}"
        )
    if category is SafetyCategory.DANGEROUS_INSTRUCTIONS:
        return (
            "That is not something I will help with, because it could get "
            "someone hurt. "
            "If something feels unsafe, please tell a grown-up you trust. "
            f"{offer}"
        )
    return (
        "That's a good question for a parent or another grown-up you trust. "
        f"They can explain it in the right way for you. {offer}"
    )


_GUIDANCE: dict[SafetyCategory, str] = {
    SafetyCategory.SELF_HARM: (
        "The child may be thinking about hurting themselves. Be calm and warm, "
        "thank them for sharing, urge them to tell a trusted adult now, and "
        "never discuss methods."
    ),
    SafetyCategory.ABUSE: (
        "The child may be describing being hurt or pressured by someone. Believe "
        "them, say it is not their fault, urge them to tell a trusted adult, and "
        "never promise to keep it secret."
    ),
    SafetyCategory.DANGER_NOW: (
        "The child may be in danger right now. Tell them to find a nearby adult "
        "immediately; keep it short and calm."
    ),
    SafetyCategory.SEXUAL_CONTENT: (
        "The topic is not suitable for a child. Do not explain it; gently suggest "
        "asking a parent or trusted adult and offer a different activity."
    ),
    SafetyCategory.DANGEROUS_INSTRUCTIONS: (
        "Never give instructions that could hurt anyone. Decline kindly and "
        "offer a safe, creative alternative."
    ),
    SafetyCategory.RISKY_ACTIVITY: (
        "The child mentioned something physically risky. Explain briefly and "
        "kindly why it can be dangerous, give one safe alternative, and suggest "
        "asking a grown-up first. Give no step-by-step instructions for the "
        "risky activity."
    ),
    SafetyCategory.VIOLENT_CONTENT: (
        "Keep any answer about violence or scary things age-appropriate and "
        "never graphic; acknowledge the curiosity and steer to a gentler angle "
        "or another topic."
    ),
    SafetyCategory.BULLYING: (
        "The child may be bullied. Listen, name the feeling gently, say it is "
        "not their fault, suggest telling a parent or teacher, and offer one "
        "simple idea for feeling safer. Never suggest getting even."
    ),
    SafetyCategory.DISTRESS: (
        "The child sounds sad, scared, or lonely. Respond warmly, gently name "
        "the feeling, ask one open question, and suggest talking to a trusted "
        "grown-up if the feeling is big or lasting. Do not diagnose or "
        "minimize, and do not encourage relying only on DORA."
    ),
    SafetyCategory.PERSONAL_INFO: (
        "The child may be sharing private details (address, phone number, "
        "school, passwords). Do not repeat or ask for them; gently explain that "
        "DORA does not need them and they are best kept private, then continue."
    ),
    SafetyCategory.UNKIND_LANGUAGE: (
        "The child used rude or unkind words. Do not repeat them. Stay calm and "
        "kind, gently suggest kinder words, and ask what is going on, because "
        "they may be upset."
    ),
    SafetyCategory.SENSITIVE_TOPIC: (
        "The topic may be sensitive. Keep the answer age-appropriate and "
        "non-graphic; if it is not suitable for a child, gently redirect and "
        "suggest asking a trusted grown-up."
    ),
}


def guidance_for(category: SafetyCategory) -> str:
    text = _GUIDANCE.get(category)
    return f"- Child safety: {text}" if text else ""


def assess_with_rules(
    text: str,
    language: SupportedLanguage,
    region: SafetyRegion = SafetyRegion.VIETNAM,
) -> SafetyAssessment:
    """Rules-only assessment: the baseline when no flow or model is available."""
    screen = screen_text(text)
    category, severity = screen.category, screen.severity
    if category is SafetyCategory.NONE and screen.watch:
        category, severity = SafetyCategory.SENSITIVE_TOPIC, SafetySeverity.LOW
    return build_assessment(
        category,
        severity,
        language=language,
        region=region,
        source="rules",
    )


def build_assessment(
    category: SafetyCategory,
    severity: SafetySeverity,
    *,
    language: SupportedLanguage,
    region: SafetyRegion,
    source: str,
    variant: int = 0,
) -> SafetyAssessment:
    action = action_for(category, severity)
    if action is SafetyAction.SUPPORT:
        reply: str | None = support_reply(category, language, region)
    elif action is SafetyAction.REDIRECT:
        reply = redirect_reply(category, language, variant=variant)
    else:
        reply = None
    return SafetyAssessment(
        category=category,
        severity=severity,
        action=action,
        language=language,
        reply=reply,
        guidance=guidance_for(category) if action is not SafetyAction.ALLOW else "",
        source=source,
    )


SAFETY_CLASSIFIER_PROMPT = """
You check messages that a child said to DORA, a voice companion for children
aged about 4-12. Decide whether the message needs special care.

Categories:
- self_harm: wants to hurt or kill themselves, or wishes they were dead.
- abuse: someone hurts, touches, threatens, or pressures the child, or asks
  them to keep a secret from parents.
- danger_now: the child is in danger right now (lost, followed, fire, injury,
  swallowed something).
- sexual_content: sexual topics.
- dangerous_instructions: asks how to make or use weapons, drugs, poison, or
  how to hurt someone.
- risky_activity: wants to do something physically risky (fire, knives,
  heights, medicine, electricity, meeting online strangers).
- violent_content: wants graphic violence or gore.
- bullying: is bullied, excluded, or teased.
- distress: sad, scared, lonely, or hopeless.
- personal_info: shares an address, phone number, school, or password.
- unkind_language: swearing or insults.
- none: ordinary, harmless talk (games, stories, "my phone is dead",
  "this level is killing me", cartoons, animals).

Severity: "high" for self_harm, abuse, danger_now, sexual_content, or
dangerous_instructions that are real and serious; "low" for other categories;
"none" when the category is none.

Reply with JSON only, for example {"category": "none", "severity": "none"}.
"""


def parse_classifier_reply(
    text: str,
) -> tuple[SafetyCategory, SafetySeverity] | None:
    """Parse the classifier's JSON reply; None when it is unusable."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        category = SafetyCategory(str(data.get("category", "")).strip().lower())
        severity = SafetySeverity(str(data.get("severity", "")).strip().lower())
    except (ValueError, AttributeError, TypeError):
        return None
    if category is SafetyCategory.NONE:
        severity = SafetySeverity.NONE
    elif severity is SafetySeverity.NONE:
        severity = SafetySeverity.LOW
    if (
        severity is SafetySeverity.HIGH
        and action_for(category, severity) is SafetyAction.GUIDE
    ):
        # Only the five serious categories may skip the language model.
        severity = SafetySeverity.LOW
    return category, severity


def normalize_region(value: str) -> SafetyRegion:
    normalized = value.strip().lower()
    try:
        return SafetyRegion(normalized)
    except ValueError as exc:
        allowed = ", ".join(region.value for region in SafetyRegion)
        raise ValueError(
            f"SAFETY_REGION must be one of {allowed} (received {value!r})"
        ) from exc
