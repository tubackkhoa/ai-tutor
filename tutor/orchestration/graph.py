"""A minimal stage graph: LangGraph's useful part without its dependencies.

- **Stages** are the nodes. Each has instructions and the tools allowed there.
- **route(state)** is the conditional edge. It runs before every model round
  and picks the stage from session state (for example "verified", "attempts").
- **Session state** is the checkpoint. ``SessionStore`` keeps it per
  conversation, so a graph resumes on the next voice turn where it stopped.

Tools update the state (verification passed, call closed), and the next round
sees the new stage at once, in the same turn.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass

from tutor.ports.tools import ToolChoice

State = MutableMapping[str, object]


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    instructions: str
    tools: tuple[str, ...] = ()
    # "required" when the stage must act, e.g. a forced transfer.
    tool_choice: ToolChoice = "auto"


class StageGraph:
    def __init__(
        self,
        stages: Sequence[Stage],
        route: Callable[[Mapping[str, object]], str],
    ) -> None:
        self._stages = {stage.name: stage for stage in stages}
        if len(self._stages) != len(stages):
            raise ValueError("Stage names must be unique")
        self._route = route

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(self._stages.values())

    def current(self, state: Mapping[str, object]) -> Stage:
        name = self._route(state)
        if name not in self._stages:
            raise KeyError(f"Router chose unknown stage {name!r}")
        return self._stages[name]


def single_stage(instructions: str, tools: Sequence[str]) -> StageGraph:
    """A graph with one stage, for agents that need no flow control."""
    stage = Stage("assist", instructions, tuple(tools))
    return StageGraph([stage], lambda _state: stage.name)
