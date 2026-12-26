"""Read what a message is doing: intent, feeling, and a few clear cases.

Text rules only, no model, so it adds no wait. A rule that does not match leaves
plain talk, which the voice model handles well by itself.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum


class Intent(str, Enum):
    ASK = "ask"
    REQUEST = "request"
    REFUSE = "refuse"
    TELL = "tell"
    PLAY = "play"
    THANK = "thank"
    AGREE = "agree"
    UNCLEAR = "unclear"


class Emotion(str, Enum):
    HAPPY = "happy"
    SAD = "sad"
    AFRAID = "afraid"
    ANGRY = "angry"
    NORMAL = "normal"


LOW_EMOTIONS = frozenset({Emotion.SAD, Emotion.AFRAID, Emotion.ANGRY})
SHORT_WORDS = 7

_ME = r"(?:mình|tớ|tôi|con|em|cháu|anh|chị)"
_YOU = r"(?:bạn|dora|cậu|em|robot)"

_STOP_WORD = (
    r"(?:thôi|dừng|im|nín|đủ rồi|stop|enough|that's enough|be quiet|shut up"
    r"|(?:đừng|không) (?:nói|kể|hát|đọc) nữa)"
)
_STOP = re.compile(
    rf"^(?:dora (?:ơi )?)?{_STOP_WORD}"
    rf"(?: (?:{_STOP_WORD}|đi|nào|lại|lặng|nhé|nha|ngay|dora|ơi|ạ|bạn|em))*$"
)
# A goodbye closes the session, so only words said to DORA about leaving now count:
# not "hôm nay con tạm biệt cô giáo", "đêm qua mình ngủ ngon" or "kể cho mình đi nhé".
_TO_DORA = (
    r"(?: (?:dora|robot|bạn|cậu|em|nhé|nha|nhá|ạ|ơi|nào|đây|rồi|thôi|luôn|everyone))"
)
_BYE = r"(?:tạm biệt|bai bai|bái bai|bye(?: bye)?|goodbye|good night|see you(?: later| tomorrow| soon)?)"
_LEAVE = r"(?:đi ngủ|đi học|đi làm|đi chơi|đi về|đi ăn cơm|về nhà|về|ngủ)"
_OPENING = rf"^(?:(?:thôi|dora|ơi|à|ừ|ok|vâng|dạ|rồi|giờ|vậy|thế|bye|chào|bạn|{_ME}|phải|xin phép|đến giờ) )*"
_GOODBYE = re.compile(
    rf"{_OPENING}{_BYE}{_TO_DORA}*(?: (?:{_ME}|hẹn|mai|good night|bye)\b.*)?$"
    rf"|(?<!nói )(?<!câu )(?<!chữ )(?<!từ )(?<!bài )(?<!hát )\b{_BYE}{_TO_DORA}*$"
    rf"|{_OPENING}(?:{_LEAVE}|đi) (?:đây|nhé|nha|thôi|trước nhé|trước đây|trước nha){_TO_DORA}*$"
    rf"|\b{_LEAVE} đây{_TO_DORA}*$"
    # Sent to sleep: "đi ngủ đi", "DORA ngủ đi nhé".
    rf"|^(?:(?:thôi|dora|robot|bạn|ơi|cậu|em) )*(?:đi )?ngủ đi{_TO_DORA}*$"
    rf"|\bchúc (?:\w+ ){{0,3}}ngủ ngon\b|^(?:(?:dora|bạn|cậu|em|ơi) )*ngủ ngon{_TO_DORA}*$"
    rf"|\b(?:hẹn gặp lại|(?:hẹn )?mai gặp(?: lại)?|mai (?:mình )?(?:nói|gặp) (?:tiếp|lại)){_TO_DORA}*$"
)
# Told about a goodbye that happened, not saying one.
_TOLD_BYE = re.compile(
    rf"\b(?:lúc nãy|vừa|mới|đã|cô giáo|cô|thầy|bố|mẹ|bà|ông|bạn ấy)(?: (?:chào|nói|bảo|{_ME}))* {_BYE}\b"
)
_STORY = re.compile(
    r"\b(?:kể|đọc)\b.{0,25}\b(?:chuyện|truyện|cổ tích|sự tích)\b(?! (?:gì|hôm|của|ở|lớp|trường))"
    r"|\b(?:tell|read) me (?:a|another|the) \w*\s?story\b"
)
_STORY_ON = re.compile(
    r"\b(?:kể (?:tiếp|nữa|thêm|đoạn|nốt)|rồi sao(?: nữa)?|sau đó(?: thì)? sao|tiếp đi|go on|what happened next)\b"
)
_LONGER = re.compile(
    r"\bsáng tác\b|\bđọc\b.{0,15}\bthơ\b|\btừng bước\b|\bgiải thích (?:kỹ|chi tiết)\b"
    r"|\bnói (?:kỹ|chi tiết|dài) hơn\b|\bstep by step\b|\bin detail\b"
)
_PLAY = re.compile(
    rf"^(?:(?:dora|giờ|hay|hay là|cùng|mình|{_ME} muốn|muốn) )*chơi\b(?! (?:gì|xong|về))"
    r"|\b(?:muốn|rủ|thử) chơi\b(?! gì)"
    rf"|\bchơi\b.{{0,30}}\b(?:đi|nhé|nha|với (?:{_ME}|nhau)(?: đi| nhé| không)?)$"
    rf"|\bđố (?:{_YOU}|vui|{_ME})\b|\bnối từ\b|\boẳn tù tì\b|\bđóng vai\b|\bgiả vờ\b|\btưởng tượng\b"
    r"|\blet's (?:play|pretend)\b"
)
# A friend who stopped playing with them, or a place to go, is no game.
_NO_PLAY = re.compile(
    r"\b(?:nghỉ|không|chẳng|chả|hết|bỏ|chỗ|nơi|điểm|khu|đồ|đi) chơi\b"
)
_UNDECIDED = re.compile(
    r"\b(?:không|chưa|chẳng) biết (?:nên )?(?:làm|chơi|nói|kể|hỏi|đọc|vẽ)(?: \w+)? gì\b"
    r"|\b(?:làm|chơi) gì (?:bây giờ|giờ|đây|cho đỡ chán)\b|\bkhông có gì (?:làm|chơi)\b"
    # "Chán quá" alone may be boredom or a bad day: plain talk finds out.
    r"|\bnothing to do\b"
)
_NOT_UNDERSTOOD = re.compile(
    r"^(?:hả|sao cơ|gì cơ|cái gì cơ|là sao|nghĩa là sao|what)(?: (?:bạn|dora|vậy|thế|cơ))?$"
    rf"|\b(?:không|chưa|chẳng|vẫn không) hiểu(?: (?:gì|lắm|rõ|{_YOU} nói.*|ý.*|cả|hết))*$"
    rf"|\b(?:nói|nhắc) lại (?:đi|xem|được không|nào|cho)\b|\b{_YOU} (?:vừa )?nói gì (?:thế|vậy|cơ|đấy)\b"
)
_ABOUT_DORA = re.compile(
    rf"\b{_YOU} là (?:ai|gì|người|robot|máy|con (?:trai|gái|người)|trai|gái)\b"
    rf"|\b{_YOU} có (?:phải(?: là)? (?:người|robot|con người|máy)|thật không"
    r"|(?:biết )?(?:buồn|đau|mệt|cô đơn|khóc|đói|sợ|yêu|nhớ mẹ|ngủ|ăn|cảm xúc|tim|bố mẹ|bạn bè))\b"
    rf"|\b{_YOU} (?:mấy|bao nhiêu) tuổi\b|\bai (?:tạo|làm|sinh) ra {_YOU}\b|\bđang làm gì (?:đấy|đó|thế|vậy)$|\bare you (?:a |an )?(?:real|human|robot|ai)\b"
)
_TEACHES = re.compile(
    r"\b(?:nó|bé|bạn|con|cái|em|chú|cô)(?: \w+)? (?:này|kia|ấy|của \w+)? ?(?:tên là|tên|gọi là) (?!gì|ai)\w+"
    r"|^đây là (?!gì|ai|cái gì|con gì)\w+|\bđặt tên\b.{0,25}\blà (?!gì)\w+"
    rf"|\b(?:{_YOU} )?nhớ (?:là|giúp|hộ|nhé|nha|giùm)\b"
)
_THANK = re.compile(
    rf"\bcảm ơn\b|\bcám ơn\b|\bthank(?:s| you)\b|\b{_YOU} (?:giỏi|hay|thông minh|dễ thương|đáng yêu|tuyệt)\b"
    rf"|\b(?:yêu|thích) {_YOU}(?: \w+)?$|^(?:giỏi|hay|tuyệt)(?: (?:quá|ghê|vời|lắm|thế))?$"
)
_DID_WELL = re.compile(
    r"\b(?:vẽ|xếp|làm|viết|nặn|xây|đọc|học|tô) (?:\w+ ){0,3}xong\b|\blàm được rồi\b"
    r"|\bvừa (?:vẽ|xếp|viết|nặn|xây|tô)\b|\bđược (?:9|10|chín|mười) điểm\b"
    rf"|\b{_ME} (?:thắng|đỗ|đậu)\b|\b(?:thắng|đỗ|đậu|biết đi xe đạp|biết bơi) rồi\b|\bi (?:did it|won)\b"
)
_GREET = re.compile(
    rf"^(?:{_ME} |xin )?chào\b(?! tạm biệt)|^(?:hello|hi|hey)\b|\b{_ME} về rồi(?: đây| nè)?$"
)
_KNOWLEDGE = re.compile(
    r"\b(?:tại sao|vì sao|sao lại|là gì|nghĩa là|để làm gì|hoạt động|why|how (?:do|does|is|are)|what(?:'s| is| are| does))\b"
    r"|\bsao \w+(?: \w+){0,3} lại\b"
)
_OPINION = re.compile(
    rf"\btheo {_YOU}\b|\b{_YOU} (?:nghĩ|thấy|thích)\b|\bnên\b.*\bhay\b|\bcái nào\b|\bcó nên\b"
)
_QUESTION = re.compile(
    r"\b(?:tại sao|vì sao|sao|gì|ai|đâu|nào|mấy|bao nhiêu|bao giờ|khi nào|thế nào|hả|nhỉ|what|why|how|who|when|where)\b"
    r"|\b(?:không|chưa|à)$"
)
_REQUEST = re.compile(
    rf"\b(?:giúp|hộ|gợi ý|chỉ (?:cho )?{_ME}|cho {_ME}|dịch|hát|kể|đọc|tìm|tính)\b|\b(?:đi|please)$"
)
_SMALL = re.compile(
    r"^(?:(?:ừ|ừm|uh|um|ờ|ok|okay|oke|vâng|dạ|có|rồi|được|được thôi|đồng ý|thế à|vậy à|à|kể đi|chơi đi"
    r"|yeah|yes|yep|sure|uh huh|hmm|nhé|luôn) ?){1,3}$"
)
_REFUSE = re.compile(
    r"^(?:thôi|khỏi|để sau|không đâu|không cần|không muốn|không thích|chẳng muốn|no thanks)\b"
    r"(?!.*\b(?:kể|hát|chơi|nói về|đọc)\b.*\bđi$)(?! (?:đùa|được rồi))"
    r"|\b(?:dừng lại|im đi|đừng (?:nói|kể|hát|hỏi)(?: \w+){0,2} nữa"
    r"|(?:không|chẳng|chả) (?:muốn|thích) (?:nói|nghe|kể|chơi|làm|trả lời)(?: \w+){0,3}|nói ít thôi|stop talking)\b"
)
_BARE_NO = re.compile(r"^(?:không|ko|chưa|no|nope)(?: \w+){0,2}$")
_OFFER = re.compile(
    r"\b(?:muốn|nhé|nha|hay là|để mình|thử|chơi|nghe|kể|cùng|want|shall|let's)\b[^.!?]*\?"
)

_NOT = r"(?<!không )(?<!hết )(?<!đỡ )(?<!chẳng )"
_SAD = re.compile(
    rf"\b{_NOT}(?:buồn(?! cười| ngủ| chán)|cô đơn|tủi thân|khóc|thất vọng|chán (?:đời|nản)|mệt|áp lực|stress"
    r"|nhớ (?:mẹ|bố|ba|bà|ông|nhà)|bị (?:\w+ ){0,2}(?:mắng|la|chê|phạt|đánh|dọa|điểm kém)|cãi nhau|(?:nghỉ|không) chơi với|mới mất|chết rồi"
    r"|sad|upset|tired|lonely|stressed|crying)\b"
)
_AFRAID = re.compile(rf"\b{_NOT}(?:sợ|lo lắng|lo quá|run quá|scared|afraid)\b")
_ANGRY = re.compile(
    rf"\b{_NOT}(?:tức (?:quá|lắm|ghê|điên|giận)|bực|giận|cáu|angry|bị (?:\w+ ){{0,2}}(?:bắt nạt|trêu))\b"
)
_HURT = re.compile(
    r"\bbị (?:\w+ ){0,3}(?:đánh|dọa|bắt nạt|trêu|đe)\b|\b(?:bullied|hit me)\b"
)
_HAPPY = re.compile(
    rf"\b{_NOT}(?:vui (?:quá|lắm|ghê|thật)|thích quá|sướng|tuyệt vời|haha|hihi|yay|happy)\b"
)
# "Bé có buồn không?", "con cáo có khóc không?" ask; they do not tell a feeling.
_ASKS_FEELING = re.compile(r"\bcó\b.{1,30}\b(?:không|chưa)$")
_ABOUT_SELF = re.compile(
    r"^(?:dora (?:ơi )?)?(?:hôm nay |nay |tối |tối nay )?(?:(?:mình|tớ|tôi)\b"
    # "con cáo", "em bé" are somebody in the story; "con buồn" is the child.
    r"|(?:con|em|cháu|anh|chị) (?:buồn|sợ|mệt|bị|khóc|đang|vừa|không|thấy|nhớ|tức|giận|bực|lo|cô đơn)\b)"
)


def words_of(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    return " ".join(re.sub(r"[^\w\s']", " ", lowered).split())


@dataclass(frozen=True, slots=True)
class Situation:
    """What the words are doing. Labels only, never the words themselves."""

    intent: Intent = Intent.TELL
    emotion: Emotion = Emotion.NORMAL
    hurt: bool = False
    # The feeling is about the speaker, not about someone in a story.
    about_self: bool = False
    question: bool = False
    stop: bool = False
    goodbye: bool = False
    greeting: bool = False
    story: bool = False
    story_on: bool = False
    longer: bool = False
    play: bool = False
    undecided: bool = False
    not_understood: bool = False
    about_dora: bool = False
    teaches: bool = False
    thanks: bool = False
    did_well: bool = False
    knowledge: bool = False
    opinion: bool = False
    # A small "ừ", "ok"; ``offered``: DORA had just suggested something.
    small: bool = False
    offered: bool = False

    @property
    def feels_low(self) -> bool:
        return self.emotion in LOW_EMOTIONS


def asks_something(reply: str | None) -> bool:
    return reply is not None and "?" in reply


def read_situation(
    text: str, *, previous_text: str | None = None, last_reply: str | None = None
) -> Situation:
    words = words_of(text)
    offered = bool(last_reply and _OFFER.search(last_reply.lower()))
    small = bool(_SMALL.match(words))
    question = "?" in text or bool(_QUESTION.search(words))
    refuse = bool(_REFUSE.search(words)) or (offered and bool(_BARE_NO.match(words)))
    play = bool(_PLAY.search(words)) and not _NO_PLAY.search(words)
    story = bool(_STORY.search(words))
    story_on = bool(_STORY_ON.search(words))
    longer = bool(_LONGER.search(words))
    thanks = bool(_THANK.search(words))
    about_self = bool(_ABOUT_SELF.search(words))
    emotion = _emotion(words)
    if not about_self and _ASKS_FEELING.search(words):
        emotion = Emotion.NORMAL
    if (
        emotion is Emotion.NORMAL
        and previous_text is not None
        and not question
        and len(words.split()) <= SHORT_WORDS
    ):
        # Right after such a message the next one is often too short to tell.
        before = _emotion(words_of(previous_text))
        emotion = before if before in LOW_EMOTIONS else emotion

    if refuse:
        intent = Intent.REFUSE
    elif play:
        intent = Intent.PLAY
    elif story or story_on or longer:
        intent = Intent.REQUEST
    elif thanks:
        intent = Intent.THANK
    elif small:
        intent = Intent.AGREE
    elif question:
        intent = Intent.ASK
    elif _REQUEST.search(words):
        intent = Intent.REQUEST
    else:
        intent = Intent.TELL if words else Intent.UNCLEAR
    return Situation(
        intent=intent,
        emotion=emotion,
        hurt=emotion in LOW_EMOTIONS and bool(_HURT.search(words)),
        about_self=about_self,
        question=question,
        stop=bool(_STOP.match(words)),
        goodbye=bool(_GOODBYE.search(words))
        and not (story or play or question or _TOLD_BYE.search(words)),
        greeting=bool(_GREET.search(words)),
        story=story,
        story_on=story_on,
        longer=longer,
        play=play,
        undecided=bool(_UNDECIDED.search(words)),
        not_understood=bool(_NOT_UNDERSTOOD.search(words)),
        about_dora=bool(_ABOUT_DORA.search(words)),
        teaches=bool(_TEACHES.search(words)) and not question,
        thanks=thanks,
        did_well=bool(_DID_WELL.search(words)) and not question,
        knowledge=bool(_KNOWLEDGE.search(words)),
        opinion=bool(_OPINION.search(words)),
        small=small,
        offered=offered,
    )


def _emotion(words: str) -> Emotion:
    for emotion, pattern in (
        (Emotion.AFRAID, _AFRAID),
        (Emotion.ANGRY, _ANGRY),
        (Emotion.SAD, _SAD),
        (Emotion.HAPPY, _HAPPY),
    ):
        if pattern.search(words):
            return emotion
    return Emotion.NORMAL
