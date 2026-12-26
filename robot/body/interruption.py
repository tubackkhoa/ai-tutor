"""What an interruption means: words over DORA's voice, and what she had said by then."""

from __future__ import annotations

import re
import unicodedata

INTERRUPTED_MARK = "… (bị ngắt lời)"
UNANSWERED_MARK = "(chưa kịp trả lời)"
# Faster than DORA speaks. Text comes ahead of its sound, so the share of the sound
# that played overstates how much of the text was heard.
MAX_SPOKEN_CHARS_PER_SECOND = 20
# This share of the words, in this order, in what DORA is saying: it is her own echo.
ECHO_SHARE = 0.75

_NAME = "(?:dora|đôra|đora|đô ra|đo ra|do ra|đồ ra|đô da|đô gia)"
_CALL = f"(?:(?:này|ê|em|bạn) )*(?:{_NAME}(?: (?:ơi|à|này|nè))? )?"
_STOP = (
    "(?:dừng|ngừng)(?: nói| kể| hát)?(?: lại)?"
    # How the recognizer often writes a short "dừng".
    "|rừng(?: lại)?"
    "|thôi(?: được rồi| đủ rồi)?"
    "|im(?: lặng| miệng| mồm)?(?: lại)?"
    "|yên(?: lặng| nào)?"
    "|nín"
    "|trật tự"
    "|đủ rồi"
    "|(?:đừng|không|thôi)(?: có)? (?:nói|kể|hát)(?: nữa)?"
    "|stop(?: it| talking)?"
    "|(?:be )?quiet"
    "|shut up"
)
_SOFTENER = "(?: (?:đi|nhé|nha|nhá|ạ|please))*"
_ONLY_STOP = re.compile(
    f"{_CALL}(?:{_STOP}){_SOFTENER}(?: (?:{_STOP}){_SOFTENER})*"
    f"(?: {_NAME}(?: (?:ơi|à|ạ))?)?"
)


def is_stop_request(text: str) -> bool:
    """The whole utterance only asks for silence; "dừng xe lại" does not."""
    return _ONLY_STOP.fullmatch(" ".join(_words(text))) is not None


def says_to_stop(text: str, reply: str) -> bool:
    """A plea for silence that is not a word of DORA's own."""
    said = f" {' '.join(_words(reply))} "
    return is_stop_request(text) and f" {' '.join(_words(text))} " not in said


def is_own_echo(text: str, reply: str) -> bool:
    """What was heard over DORA is a piece of what she was saying herself."""
    heard, said = _words(text), _words(reply)
    # One or two words in common are a coincidence, or an answer.
    if len(heard) < 3:
        return False
    # The longest common subsequence, within a stretch of about the same length.
    longest = 0
    reach = len(heard) + 2
    for start in range(max(1, len(said) - len(heard) + 1)):
        row = [0] * (len(heard) + 1)
        for word in said[start : start + reach]:
            previous = 0
            for i, other in enumerate(heard, 1):
                above = row[i]
                row[i] = previous + 1 if word == other else max(above, row[i - 1])
                previous = above
        longest = max(longest, row[-1])
    return longest / len(heard) >= ECHO_SHARE


def heard_part(
    text: str, *, heard_seconds: float, total_seconds: float, complete: bool
) -> str:
    """The part of a reply that reached the loudspeaker, cut between words."""
    if not text or heard_seconds <= 0 or total_seconds <= 0:
        return ""
    length = min(1.0, heard_seconds / total_seconds) * len(text)
    if not complete:
        length = min(length, heard_seconds * MAX_SPOKEN_CHARS_PER_SECOND)
    end = int(length)
    if end >= len(text):
        return text.strip()
    heard = text[:end]
    # A word cut in the middle was not heard as a word.
    return (heard if text[end].isspace() else re.sub(r"\S+$", "", heard)).strip()


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"[^\w\s]", " ", text).split()
