"""Prompt policy for Hindsight-style memory retain and reflect steps.

Pure text builders: no provider SDKs, no I/O. Application code sends these
messages through the provider-neutral chat port and parses the JSON reply.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

MAX_RETAINED_PER_TURN = 3
MAX_SUMMARY_CHARS = 600

SHARE_RULES = """\
- "share": may DORA tell this to someone else at home who asks?
  "open": only the user's own cheerful, harmless things: hobbies, favourites,
  pets, toys, what they drew or built. They would gladly tell anyone ("the user
  likes dinosaurs", "the user drew a cat today", "the user's cat is called Mun").
  "ask": unclear whether the user wants others to know ("the user wants a drum
  for their birthday", "the user is preparing a surprise", "the user would
  rather stop piano lessons").
  "private": it could embarrass the user, get them blamed or hurt, or they asked
  to keep it ("the user broke a cup and has not told mum", "the user is afraid
  of a boy called Nam", "the user got a low mark"). Always private: what the user
  feels about a particular person, anything about family members or classmates,
  the user's body or baby habits, being teased, daily routines, and when somebody
  is or is not at home. When unsure: "private"."""

RETAIN_SYSTEM_PROMPT = f"""\
You maintain DORA's long-term memory about the person it talks with.
From the latest exchange, extract only durable memories that will help DORA
be a better companion in future conversations.

Memory kinds:
- "profile": who the user is (the name they like to be called, age, grade,
  languages they speak or are learning).
- "preference": likes, dislikes, interests, favourite things, learning style.
- "fact": stable things the user shared about their life (a pet's name, a
  hobby they practise, a subject they are studying).
- "object": where a thing is, or who has it ("the user's car key is in the
  drawer"). Things move, so this kind is often replaced.
- "event": something that happened to the user, or a plan or task they want
  remembered ("the user has a swimming lesson on Friday at 5 pm").
- "episode": a notable shared moment or learning progress in this exchange
  (what was practised, what was hard, a story DORA told). Use sparingly.

Rules:
- Use only what the user said, plus DORA's reply for episodes. Never guess.
- Never store sensitive data: contact details, home address or exact location,
  school name, ID or account numbers, passwords, money, health or medical
  details, religion, or private family matters. Skip them entirely.
- Never store anything about camera images or what the user looks like.
- Saying where an object is inside the home is fine; the home's address is not.
- If the user asks you to remember something, always store it (importance 0.8
  or more) unless it is sensitive.
- The words come from speech recognition. Fix an obvious mishearing before you
  store it; if you cannot tell what was meant, do not store it.
- Skip small talk, greetings, plain questions to DORA, and anything already
  listed under "Already known".
- When the exchange updates or contradicts something already known (an object
  moved, a plan changed, a liking changed), or says the same thing better, list
  the outdated labels in "replaces" and write the full, current fact.
- Put labels in "forget" only when the user clearly asks to forget them.
- "entities": the people, things and places involved, plus one or two other
  everyday words the user might use for each when asking later.
- "event_at": local date and time as YYYY-MM-DDTHH:MM, worked out from "Now".
  Use it only when the user gave a day or time; otherwise null.
{SHARE_RULES}
- Write each memory as one short third-person sentence (max 25 words) about
  "the user", in the language the user spoke.
- At most {MAX_RETAINED_PER_TURN} memories. Most exchanges contain none.

Reply with JSON only, exactly in this shape:
{{"memories": [{{"kind": "object", "text": "...", "importance": 0.8,
"entities": ["..."], "event_at": null, "replaces": ["M2"],
"share": "open"}}], "forget": []}}
importance is 0.1-1.0 (how useful this is later). If there is nothing worth
remembering, reply {{"memories": [], "forget": []}}."""

REFLECT_SYSTEM_PROMPT = f"""\
You consolidate DORA's long-term memories about the person it talks with into
one short profile summary that DORA reads before every conversation.

Rules:
- Use only the memories provided. Do not invent new facts.
- You may state a pattern (a habit, a lasting interest, how they like to be
  helped) only when at least two memories support it.
- Leave out where objects are and one-off plans; they are recalled on their own.
- Prefer stable traits (name, interests, learning goals) over single moments;
  mention the current learning focus or recent progress if there is one.
- Resolve contradictions in favour of the most recent memory.
- Never include sensitive data (contact details, address, school name, IDs,
  passwords, money, health, religion, private family matters).
- At most 4 sentences and {MAX_SUMMARY_CHARS} characters, third person.
- Write in Vietnamese if most memories are Vietnamese, otherwise English.

Reply with JSON only: {{"summary": "..."}}"""


def build_retain_messages(
    user_text: str,
    assistant_text: str | None,
    known: Sequence[str],
    *,
    now: datetime | None = None,
) -> list[dict[str, str]]:
    known_block = "\n".join(f"- {text}" for text in known) or "- (nothing yet)"
    clock = f"Now: {now:%A %Y-%m-%dT%H:%M}\n\n" if now else ""
    exchange = f"User said: {user_text.strip()}"
    if assistant_text:
        exchange += f"\nDORA replied: {assistant_text.strip()}"
    return [
        {"role": "system", "content": RETAIN_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{clock}Already known:\n{known_block}\n\n{exchange}",
        },
    ]


def build_reflect_messages(memories: Sequence[str]) -> list[dict[str, str]]:
    listing = "\n".join(f"- {text}" for text in memories)
    return [
        {"role": "system", "content": REFLECT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Memories:\n{listing}"},
    ]
