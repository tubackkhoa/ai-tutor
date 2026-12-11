"""Prompt policy for Hindsight-style memory retain and reflect steps.

Pure text builders: no provider SDKs, no I/O. Application code sends these
messages through the provider-neutral chat port and parses the JSON reply.
"""

from __future__ import annotations

from collections.abc import Sequence

MAX_RETAINED_PER_TURN = 3
MAX_SUMMARY_CHARS = 420

RETAIN_SYSTEM_PROMPT = f"""\
You maintain DORA's long-term memory about the child it talks with.
From the latest exchange, extract only durable memories that will help DORA
be a better companion and tutor in future conversations.

Memory kinds:
- "profile": who the user is (the name they like to be called, age, grade,
  languages they speak or are learning).
- "preference": likes, dislikes, interests, favourite things, learning style.
- "fact": stable things the user shared about their life (a pet's name, a
  hobby they practise, a subject they are studying).
- "episode": a notable shared moment or learning progress in this exchange
  (what was practised, what was hard, a story DORA told). Use sparingly.

Rules:
- Use only what the user said, plus DORA's reply for episodes. Never guess.
- Never store sensitive data: contact details, home address or exact location,
  school name, ID or account numbers, passwords, money, health or medical
  details, religion, or private family matters. Skip them entirely.
- Never store anything about camera images or what the user looks like.
- Skip small talk, greetings, plain questions to DORA, and anything already
  listed under "Already known".
- Write each memory as one short third-person sentence (max 25 words) about
  "the user", in the language the user spoke.
- At most {MAX_RETAINED_PER_TURN} memories. Most exchanges contain none.

Reply with JSON only, exactly in this shape:
{{"memories": [{{"kind": "preference", "text": "...", "importance": 0.7}}]}}
importance is 0.1-1.0 (how useful this is later). If there is nothing worth
remembering, reply {{"memories": []}}."""

REFLECT_SYSTEM_PROMPT = f"""\
You consolidate DORA's long-term memories about the child it talks with into
one short profile summary that DORA reads before every conversation.

Rules:
- Use only the memories provided. Do not invent or infer new facts.
- Prefer stable traits (name, interests, learning goals) over single moments;
  mention the current learning focus or recent progress if there is one.
- Resolve contradictions in favour of the most recent memory.
- Never include sensitive data (contact details, address, school name, IDs,
  passwords, money, health, religion, private family matters).
- At most 3 sentences and {MAX_SUMMARY_CHARS} characters, third person.
- Write in Vietnamese if most memories are Vietnamese, otherwise English.

Reply with JSON only: {{"summary": "..."}}"""


def build_retain_messages(
    user_text: str,
    assistant_text: str | None,
    known: Sequence[str],
) -> list[dict[str, str]]:
    known_block = "\n".join(f"- {text}" for text in known) or "- (nothing yet)"
    exchange = f"User said: {user_text.strip()}"
    if assistant_text:
        exchange += f"\nDORA replied: {assistant_text.strip()}"
    return [
        {"role": "system", "content": RETAIN_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Already known:\n{known_block}\n\n{exchange}",
        },
    ]


def build_reflect_messages(memories: Sequence[str]) -> list[dict[str, str]]:
    listing = "\n".join(f"- {text}" for text in memories)
    return [
        {"role": "system", "content": REFLECT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Memories:\n{listing}"},
    ]
