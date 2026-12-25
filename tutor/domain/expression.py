"""DORA's facial expressions: which exist, when to use them, and how the model asks.

static/data/expressions.json holds how each one looks; a test keeps both lists equal.
"""

from __future__ import annotations

from dataclasses import dataclass

# The ones the language model may choose, with the situation each is for.
MODEL_EXPRESSIONS: dict[str, str] = {
    "neutral": "default",
    "happy": "good news, fun together",
    "curious": "they show or tell something new; you ask",
    "surprised": "something unexpected",
    "gentle": "soft, evening, they are tired",
    "smile": "light agreement",
    "excited": "a game or adventure starts",
    "giggle": "something is funny",
    "playful": "teasing, riddles",
    "wink": "closing a joke",
    "proud_of_you": "praise one specific thing they did",
    "grateful": "they praised, taught or helped you",
    "engrossed": "they tell a long story",
    "thinking": "working something out",
    "hesitant": "someone asks about another person's matters",
    "realize": "you just understood or remembered",
    "confused": "you did not follow",
    "unsure": "you are not certain it is right",
    "amazed": "a drawing, nature, something beautiful",
    "anticipating": "you wait for their guess or find",
    "peering": "you look closely at a picture they sent",
    "empathetic": "they share an ordinary sad thing",
    "comforting": "the sentence after empathy",
    "concerned": "they say they hurt, are tired or scared",
    "serious": "safety, refusing something dangerous",
    "greeting": "hello at the start",
    "shy": "they praise you a lot",
    "sorry": "you misheard or were wrong",
    "goodbye": "cheerful goodbye",
}
# Reflexes the system shows when DORA is called by name.
SYSTEM_EXPRESSIONS = frozenset({"attentive", "obedient"})
EXPRESSION_IDS = frozenset(MODEL_EXPRESSIONS) | SYSTEM_EXPRESSIONS
# In a safety turn a cheerful face would be wrong whatever the model asks for.
SAFETY_EXPRESSIONS = frozenset(
    {"neutral", "gentle", "empathetic", "comforting", "concerned", "serious"}
)
MAX_CUES = 3
# When the model tags nothing, the face follows the behavior plan.
FROM_SCREEN_EXPRESSION = {
    "neutral": "neutral",
    "warm": "smile",
    "playful": "playful",
    "encouraging": "happy",
    "empathetic": "empathetic",
    "cautious": "serious",
}


@dataclass(frozen=True, slots=True)
class ExpressionCue:
    id: str
    intensity: int = 2


FACE_PROMPT = (
    """YOUR FACE
You have a face on screen. Before a sentence whose feeling differs from the last one, write a tag like
[[FACE:curious:2]] and then the sentence. The number is strength: 1 light, 2 normal, 3 strong.
Always tag the first sentence. Use at most 3 tags in a reply. Never mention the tags or describe your face in words.
When you reply with only [[LOOK]] or [[SILENT]], write no tag before it.
Pick what you, DORA, would show, not what the other person feels. When they are sad you are caring, never sad.
Tags: """
    + "; ".join(f"{name} ({use})" for name, use in MODEL_EXPRESSIONS.items())
    + "."
)
