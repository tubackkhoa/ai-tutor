"""How DORA decides what to do with a turn, as a LangGraph state graph.

```text
START -> perceive -> understand -> arbitrate -+-> one step ----------+-> coordinate -> END
                                              +-> comfort beside it -+
```

- ``perceive``: what is certain about this turn, before its words (safety verdict,
  nothing heard, a picture, DORA speaking first).
- ``understand``: intent, feeling and a few clear cases (``domain/situation.py``).
- ``arbitrate``: exactly one behaviour. Exclusions come first (safety, an offer
  just refused, no invitations after a worrying disclosure), then the first
  fitting case in order. The reason and what lost are kept.
- the step adds only its own few lines (``domain/dialogue_steps.py``).
- ``coordinate``: what holds across steps: whether to ask back, offers, the name,
  a break, and how to read a transcript.

Rules only: no model is asked here, so it adds no wait, and the same turn always
gives the same plan (``early_reply.py`` depends on that). The voice model is
called once afterwards and streams as before; looking through the camera and
running tools stay its own decisions (``agent.py``).

The child-safety flow (``safety_flow.py``) runs before this one and wins. If
LangGraph cannot be imported the same functions run without the graph.
"""

from __future__ import annotations

import logging
import operator
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any, TypedDict

from tutor.domain.age_group import LENGTH_GUIDANCE, LONG_GUIDANCE, AgeGroup
from tutor.domain.dialogue_steps import (
    ASKS_BY_ITSELF,
    BEHAVIOR_OF,
    BREAK_GUIDANCE,
    FIRST_TODAY,
    HEARING_GUIDANCE,
    HURT_GUIDANCE,
    MAY_ASK,
    MAY_SUGGEST_BREAK,
    NEEDS_ROOM,
    NEVER_ASKS,
    NO_NAME,
    NO_OFFERS,
    NO_QUESTION,
    SAY_AGAIN_TWICE,
    SHOWN_GUIDANCE,
    SHOWN_WAYS,
    STEP_GUIDANCE,
    STORY_END,
    STORY_ON,
    STORY_START,
    Behavior,
    Step,
)
from tutor.domain.situation import Intent, Situation, asks_something, read_situation

logger = logging.getLogger(__name__)
STORY_PARTS = 4


@dataclass(frozen=True, slots=True)
class TalkFacts:
    """What earlier turns of this conversation mean for this one."""

    first_turn: bool = False
    first_today: bool = False
    refused: bool = False
    worried: bool = False
    break_due: bool = False
    story_part: int = 0
    playing: bool = False
    shown: int = 0
    said_again: int = 0
    # They felt bad a turn or two ago.
    comforting: bool = False


@dataclass(frozen=True, slots=True)
class Moment:
    """All the flow may look at. Holds no memories and no pictures."""

    text: str
    previous_text: str | None = None
    last_reply: str | None = None
    spoken: bool = False
    unheard: bool = False
    initiative: bool = False
    owner: bool = True
    safety: bool = False
    looking: bool = False
    learning: bool = False
    practice: bool = False
    name_just_used: bool = False
    age_group: AgeGroup = AgeGroup.EVERYONE
    # What the voice and face check found, if they ask who they are.
    recognition: str = ""
    talk: TalkFacts = field(default_factory=TalkFacts)


@dataclass(frozen=True, slots=True)
class DialoguePlan:
    behavior: Behavior
    # Codes, never words of the conversation.
    reason: str
    rejected: tuple[str, ...]
    intent: Intent
    steps: tuple[Step, ...]
    guidance: str
    # For the next turns.
    story_part: int = 0
    playing: bool = False
    shown: bool = False
    said_again: bool = False
    refused: bool = False
    lifts_refusal: bool = False
    suggests_break: bool = False
    # They are leaving: nothing more is expected after this reply.
    leaving: bool = False


@dataclass(frozen=True, slots=True)
class _Choice:
    step: Step
    reason: str
    rejected: tuple[str, ...] = ()
    comfort: bool = False
    story_part: int = 0


class DialogueState(TypedDict, total=False):
    moment: Moment
    # Settled before the words are read.
    given: _Choice | None
    situation: Situation
    choice: _Choice
    # (position, text): parallel steps may finish in any order.
    notes: Annotated[list[tuple[int, str]], operator.add]
    suggests_break: bool


_POSITION = {step: position for position, step in enumerate(Step)}
_AFTER_STEPS = len(Step)
# Being kind about a bad feeling goes along with these; other steps replace it.
_BESIDE_COMFORT = frozenset(
    {Step.GOODBYE, Step.ACCEPT_NO, Step.RECOGNIZE, Step.LOOK, Step.PLAY, Step.CHOOSE}
)
_OFFERS = frozenset({Step.CHOOSE, Step.PLAY, Step.SHOWN})


def _perceive(state: DialogueState) -> DialogueState:
    moment = state["moment"]
    given = None
    if moment.initiative:
        given = _Choice(Step.NOTICE_MOOD, "mood_seen")
    elif moment.unheard:
        given = _Choice(Step.ASK_AGAIN, "not_heard", ("answer:not_heard",))
    elif moment.safety:
        given = _Choice(Step.KEEP_SAFE, "safety", ("anything_else:safety",))
    return {"given": given}


def _understand(state: DialogueState) -> DialogueState:
    moment = state["moment"]
    if state["given"] is not None:
        unclear = moment.unheard or moment.initiative
        intent = Intent.UNCLEAR if unclear else Intent.TELL
        return {"situation": Situation(intent=intent)}
    return {
        "situation": read_situation(
            moment.text,
            previous_text=moment.previous_text,
            last_reply=moment.last_reply,
        )
    }


def _arbitrate(state: DialogueState) -> DialogueState:
    given = state["given"]
    if given is not None:
        return {"choice": given}
    moment, found = state["moment"], state["situation"]
    talk = moment.talk
    excluded: list[str] = []
    fitting = [(step, why) for fits, step, why in _cases(moment, found) if fits]
    if talk.worried:
        # What they ask for themselves stays; DORA only starts nothing playful.
        excluded = [
            f"{step.value}:after_worry"
            for step, _ in fitting
            if step in _OFFERS and found.intent is not Intent.PLAY
        ]
        fitting = [
            (step, why)
            for step, why in fitting
            if step not in _OFFERS or found.intent is Intent.PLAY
        ]
    if talk.refused:
        excluded.append("suggest:just_refused")
    step, reason = fitting[0]
    lost = [
        f"{other.value}:{why}"
        for other, why in fitting[1:]
        if other not in {step, Step.CHAT}
    ]
    story_part = 0
    if step is Step.TELL_STORY:
        going_on = talk.story_part and not found.story
        story_part = talk.story_part + 1 if going_on else 1
    return {
        "choice": _Choice(
            step,
            reason,
            tuple(dict.fromkeys(excluded + lost)),
            comfort=found.feels_low and step in _BESIDE_COMFORT,
            story_part=story_part,
        )
    }


def _cases(moment: Moment, found: Situation) -> list[tuple[bool, Step, str]]:
    """Every case in order of priority; the first that fits is the turn's step."""
    talk = moment.talk
    # A feeling of their own ends a story; "the fox was crying" does not.
    own_feeling = found.feels_low and found.about_self
    in_story = 0 < talk.story_part < STORY_PARTS and not own_feeling
    asks = found.intent in {Intent.ASK, Intent.REQUEST}
    return [
        # What they ask of DORA, or tell her to leave.
        (found.stop, Step.STAY_QUIET, "told_to_stop"),
        (bool(moment.recognition), Step.RECOGNIZE, "asks_who_they_are"),
        (moment.looking and asks, Step.LOOK, "asks_about_what_they_show"),
        (moment.looking, Step.SHOWN, "shows_something"),
        (found.goodbye, Step.GOODBYE, "leaving"),
        (found.not_understood, Step.SAY_AGAIN, "did_not_understand"),
        (found.intent is Intent.REFUSE, Step.ACCEPT_NO, "refused"),
        (found.story, Step.TELL_STORY, "wants_story"),
        (found.play, Step.PLAY, "wants_to_play"),
        (found.longer, Step.LONGER, "wants_more_detail"),
        (moment.practice, Step.PRACTISE, "wants_to_practise"),
        (in_story, Step.TELL_STORY, "story_goes_on"),
        (found.undecided, Step.CHOOSE, "does_not_know_what_to_do"),
        (talk.playing and not own_feeling, Step.PLAY, "game_goes_on"),
        (found.about_dora, Step.ABOUT_DORA, "asks_about_dora"),
        (found.feels_low, Step.COMFORT, "feels_bad"),
        (found.small and talk.comforting, Step.COMFORT, "still_feels_bad"),
        # What they tell her.
        (found.teaches, Step.LEARN_FROM_THEM, "teaches_something"),
        (found.did_well, Step.PRAISE, "did_something"),
        (found.thanks, Step.THANKED, "thanks"),
        (
            ((moment.learning and asks) or found.knowledge) and not found.opinion,
            Step.TEACH,
            "wants_to_know",
        ),
        (found.greeting, Step.GREET, "greets"),
        (
            found.small and asks_something(moment.last_reply),
            Step.DO_IT,
            "said_yes",
        ),
        (found.small, Step.LISTEN_ON, "only_listening"),
        (True, Step.CHAT, "talks"),
    ]


def _steps(state: DialogueState) -> list[str]:
    choice = state["choice"]
    steps = [choice.step]
    if choice.comfort:
        steps.append(Step.COMFORT)
    return [step.value for step in steps]


def _run_step(step: Step, state: DialogueState) -> DialogueState:
    moment, choice = state["moment"], state["choice"]
    text = STEP_GUIDANCE.get(step, "")
    if step is Step.RECOGNIZE:
        text = moment.recognition
    elif step is Step.TELL_STORY:
        text = (
            STORY_START
            if choice.story_part == 1
            else (
                STORY_END
                if choice.story_part >= STORY_PARTS
                else STORY_ON.format(part=choice.story_part)
            )
        )
    elif step is Step.COMFORT and state["situation"].hurt:
        text = HURT_GUIDANCE
    elif step is Step.SHOWN:
        way = SHOWN_WAYS[moment.talk.shown % len(SHOWN_WAYS)]
        text = SHOWN_GUIDANCE.format(way=way)
    elif step is Step.SAY_AGAIN and moment.talk.said_again:
        text = SAY_AGAIN_TWICE
    return {"notes": [(_POSITION[step], text)]}


def _coordinate(state: DialogueState) -> DialogueState:
    moment, choice = state["moment"], state["choice"]
    talk, step = moment.talk, choice.step
    if step is Step.STAY_QUIET or step is Step.NOTICE_MOOD:
        return {"notes": [], "suggests_break": False}
    lines: list[str] = []
    if step in NEVER_ASKS or (
        step not in ASKS_BY_ITSELF
        and not choice.comfort
        and asks_something(moment.last_reply)
    ):
        lines.append(NO_QUESTION)
    elif step not in ASKS_BY_ITSELF and not choice.comfort:
        lines.append(MAY_ASK)
    if (talk.refused or talk.worried) and step not in {Step.KEEP_SAFE, Step.PLAY}:
        lines.append(NO_OFFERS)
    if moment.name_just_used:
        lines.append(NO_NAME)
    suggests_break = (
        talk.break_due and moment.owner and step in MAY_SUGGEST_BREAK
    ) and not talk.worried
    if suggests_break:
        lines.append(BREAK_GUIDANCE)
    if step is Step.GREET and talk.first_today and moment.owner:
        lines.append(FIRST_TODAY)
    lengths = LONG_GUIDANCE if step in NEEDS_ROOM else LENGTH_GUIDANCE
    if moment.age_group in lengths:
        lines.append(lengths[moment.age_group])
    notes = [(_AFTER_STEPS, "\n".join(lines))]
    if moment.spoken and not moment.unheard:
        notes.append((_AFTER_STEPS + 1, HEARING_GUIDANCE))
    return {"notes": notes, "suggests_break": suggests_break}


_STAGES: tuple[tuple[str, Callable[[DialogueState], DialogueState]], ...] = (
    ("perceive", _perceive),
    ("understand", _understand),
    ("arbitrate", _arbitrate),
)


class DialogueFlow:
    def __init__(self) -> None:
        self._graph: Any | None = None
        self._failed = False
        self._lock = threading.Lock()

    @property
    def status(self) -> str:
        if self._graph is not None:
            return "langgraph"
        return "rules" if self._failed else "not_started"

    def warmup(self) -> None:
        """Compile the graph once; LangGraph's import is slow on small devices."""
        with self._lock:
            if self._graph is None and not self._failed:
                try:
                    self._graph = _compile()
                except Exception:
                    self._failed = True
                    logger.exception("Dialogue graph unavailable; using plain steps")

    def plan(self, moment: Moment) -> DialoguePlan:
        if self._graph is None and not self._failed:
            self.warmup()
        start: DialogueState = {"moment": moment, "notes": []}
        state = (
            self._graph.invoke(start)
            if self._graph is not None
            else _without_graph(start)
        )
        choice, found = state["choice"], state["situation"]
        notes = sorted(state["notes"], key=lambda note: note[0])
        steps = tuple(Step(name) for name in _steps(state))
        asked_for = found.play or found.story or found.undecided
        return DialoguePlan(
            behavior=BEHAVIOR_OF.get(choice.step, Behavior.ANSWER),
            reason=choice.reason,
            rejected=choice.rejected,
            intent=found.intent,
            steps=steps,
            guidance="\n\n".join(text for _, text in notes if text),
            story_part=choice.story_part,
            playing=choice.step is Step.PLAY,
            shown=choice.step is Step.SHOWN,
            said_again=choice.step is Step.SAY_AGAIN,
            refused=choice.step in {Step.ACCEPT_NO, Step.STAY_QUIET},
            lifts_refusal=asked_for and choice.step is not Step.ACCEPT_NO,
            suggests_break=state["suggests_break"],
            leaving=choice.step is Step.GOODBYE,
        )


def _without_graph(start: DialogueState) -> DialogueState:
    state: DialogueState = {**start}
    for _, stage in _STAGES:
        state.update(stage(state))
    notes = [
        note for name in _steps(state) for note in _run_step(Step(name), state)["notes"]
    ]
    last = _coordinate(state)
    state.update(last)
    state["notes"] = notes + last["notes"]
    return state


def _compile() -> Any:
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(DialogueState)
    before = START
    for name, stage in _STAGES:
        graph.add_node(name, stage)
        graph.add_edge(before, name)
        before = name
    graph.add_node("coordinate", _coordinate)
    for step in Step:
        graph.add_node(step.value, partial(_run_step, step))
        graph.add_edge(step.value, "coordinate")
    graph.add_conditional_edges(
        before, _steps, {step.value: step.value for step in Step}
    )
    graph.add_edge("coordinate", END)
    return graph.compile()
