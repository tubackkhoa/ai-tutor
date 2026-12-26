"""What one conversation has to keep between turns to behave well.

Times and counts only, never words. Lives in memory with the scene
(scene.py), so a planned turn that may not count works on a copy.
"""

from __future__ import annotations

from dataclasses import dataclass

from tutor.domain.dialogue_steps import Step
from tutor.orchestration.dialogue_flow import DialoguePlan, TalkFacts

REFUSED_REST_SECONDS = 300.0
WORRY_REST_SECONDS = 600.0
BREAK_AFTER_SECONDS = 1200.0
# Coming back sooner than this goes on with the same stretch of talking.
SAME_STRETCH_SECONDS = 300.0
# A game nobody mentions any more is over.
PLAY_TURNS = 12
# How long a small "ừ" still belongs to a bad feeling.
COMFORT_TURNS = 2


@dataclass(slots=True)
class TalkState:
    turns: int = 0
    stretch_since: float | None = None
    last_at: float | None = None
    break_at: float | None = None
    refused_at: float | None = None
    worried_at: float | None = None
    story_part: int = 0
    play_turns: int = 0
    shown: int = 0
    said_again: int = 0
    comfort_turns: int = 0

    def facts(self, now: float, *, first_today: bool = False) -> TalkFacts:
        """The state as the flow may see it; notes that a turn is happening."""
        if (
            self.stretch_since is None
            or self.last_at is None
            or now - self.last_at > SAME_STRETCH_SECONDS
        ):
            self.stretch_since, self.break_at = now, None
        self.last_at = now
        since = max(self.stretch_since, self.break_at or self.stretch_since)
        return TalkFacts(
            first_turn=self.turns == 0,
            first_today=first_today,
            refused=_within(self.refused_at, now, REFUSED_REST_SECONDS),
            worried=_within(self.worried_at, now, WORRY_REST_SECONDS),
            break_due=now - since >= BREAK_AFTER_SECONDS,
            story_part=self.story_part,
            playing=self.play_turns > 0,
            shown=self.shown,
            said_again=self.said_again,
            comforting=self.comfort_turns > 0,
        )

    def planned(self, plan: DialoguePlan, now: float, *, worrying: bool) -> None:
        self.turns += 1
        if worrying:
            self.worried_at = now
        if plan.refused:
            self.refused_at = now
        elif plan.lifts_refusal:
            self.refused_at = None
        if plan.suggests_break:
            self.break_at = now
        self.story_part = plan.story_part
        self.play_turns = (self.play_turns + 1) % PLAY_TURNS if plan.playing else 0
        self.shown += plan.shown
        self.comfort_turns = (
            COMFORT_TURNS
            if Step.COMFORT in plan.steps
            else max(0, self.comfort_turns - 1)
        )
        self.said_again = self.said_again + 1 if plan.said_again else 0


def _within(at: float | None, now: float, seconds: float) -> bool:
    return at is not None and now - at < seconds
