"""The voice that goes with a face, so both show one feeling at a time."""

from tutor.ports.tts import VoiceStyle

# Expressions not listed are spoken normally. An untagged reply shows "smile", so
# that is the everyday voice too. Caring faces are gentle, never sad.
STYLE_OF_EXPRESSION: dict[str, VoiceStyle] = {
    "happy": VoiceStyle.HAPPY,
    "giggle": VoiceStyle.HAPPY,
    "playful": VoiceStyle.HAPPY,
    "wink": VoiceStyle.HAPPY,
    "proud_of_you": VoiceStyle.HAPPY,
    "grateful": VoiceStyle.HAPPY,
    "realize": VoiceStyle.HAPPY,
    "greeting": VoiceStyle.HAPPY,
    "goodbye": VoiceStyle.HAPPY,
    "excited": VoiceStyle.EXCITED,
    "amazed": VoiceStyle.EXCITED,
    "surprised": VoiceStyle.EXCITED,
    "curious": VoiceStyle.CURIOUS,
    "anticipating": VoiceStyle.CURIOUS,
    "peering": VoiceStyle.CURIOUS,
    "gentle": VoiceStyle.GENTLE,
    "empathetic": VoiceStyle.GENTLE,
    "comforting": VoiceStyle.GENTLE,
    "concerned": VoiceStyle.GENTLE,
    "sorry": VoiceStyle.GENTLE,
    "shy": VoiceStyle.GENTLE,
    "serious": VoiceStyle.SERIOUS,
}


def style_for(expression: str) -> VoiceStyle:
    return STYLE_OF_EXPRESSION.get(expression, VoiceStyle.NORMAL)
