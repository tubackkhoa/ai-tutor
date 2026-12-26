"""How old the person is, chosen by a grown-up: it sets how much DORA says at once.

Never guessed from a voice, a face or what somebody says about themselves, and
nothing said to DORA can change it.
"""

from __future__ import annotations

from enum import Enum


class AgeGroup(str, Enum):
    # No child in particular: DORA's usual one or two sentences.
    EVERYONE = "everyone"
    CHILD_4_6 = "4-6"
    CHILD_7_10 = "7-10"


LENGTH_GUIDANCE: dict[AgeGroup, str] = {
    AgeGroup.CHILD_4_6: """\
- They are 4 to 6 years old. This limit beats every other length given: the whole reply is one or two sentences, \
each at most 12 words, a question included. One idea only, in words a small child says every day; no figures of \
speech, no technical words.""",
    AgeGroup.CHILD_7_10: """\
- They are 7 to 10 years old. This limit beats every other length given: the whole reply is at most three short \
sentences, a question included. Plain words; if a new word is needed, say what it means in passing.""",
}

# A story or something long they asked for needs more room, in the same words.
LONG_GUIDANCE: dict[AgeGroup, str] = {
    AgeGroup.CHILD_4_6: """\
- They are 4 to 6 years old: at most four sentences in all, each at most 12 words, in words a small child says every \
day. Then stop; more can follow when they ask.""",
    AgeGroup.CHILD_7_10: """\
- They are 7 to 10 years old: at most five short sentences in all, in plain words. Then stop; more can follow when \
they ask.""",
}
