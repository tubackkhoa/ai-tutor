"""Run one turn of a scenario agent: session -> stage graph -> tool loop -> ticket.

``AgentRuntime.stream`` yields reply text plus ``AgentActivity`` records, so the
turn service can speak the text and show the tool steps. DORA does not come
through here; its turns keep the existing path.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tutor.domain.vi_speech import spoken_digits_to_numbers
from tutor.orchestration.apps.catalog import BY_FUNCTION_NAME, TOOLS, ToolDef
from tutor.orchestration.apps.world import MockWorld
from tutor.orchestration.loop import RoundPlan, ToolActivity, run_tool_loop
from tutor.orchestration.profiles import AgentProfile
from tutor.orchestration.session import SessionStore
from tutor.orchestration.tickets import (
    Ticket,
    TicketStore,
    TicketTurn,
    ToolRecord,
    fill_assistant_ticket,
    fill_hotline_ticket,
    turn_status,
)
from tutor.ports.tools import ToolCallingChatModel, ToolSpec

logger = logging.getLogger(__name__)


class UnknownAgentError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AgentActivity:
    """A finished tool call, for the activity panel (never spoken)."""

    tool: str
    status: str
    summary: str
    stage: str


class AppToolWorkflow:
    """One simulated app tool exposed to the model as a function."""

    def __init__(self, tool: ToolDef, world: MockWorld, announcement: str) -> None:
        self.tool = tool
        self._world = world
        self._announcement = announcement
        self._spec = tool.spec()

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    def announcement(self, language: str) -> str:
        return self._announcement

    async def run(self, arguments: Mapping[str, object]) -> str:
        return self._world.call(self.tool.name, arguments)


@dataclass(slots=True)
class AgentSession:
    profile: AgentProfile
    world: MockWorld
    workflows: dict[str, AppToolWorkflow]
    call_ticket: Ticket | None = None
    # Assistant request still waiting for the user (confirmation, missing value):
    # the next turn continues it instead of opening a new ticket.
    waiting_ticket: Ticket | None = None
    ticket_ids: list[str] = field(default_factory=list)


class AgentRuntime:
    def __init__(
        self,
        llm: ToolCallingChatModel | None,
        profiles: Mapping[str, AgentProfile],
        tickets: TicketStore,
        *,
        history_limit: int = 12,
        tool_timeout_seconds: float = 10.0,
        session_ttl_seconds: float = 3_600,
        max_sessions: int = 200,
    ) -> None:
        self._llm = llm
        self._profiles = dict(profiles)
        self._tickets = tickets
        self._history_limit = max(0, history_limit)
        self._tool_timeout_seconds = tool_timeout_seconds
        self._sessions: SessionStore[AgentSession] = SessionStore(
            self._new_session,
            ttl_seconds=session_ttl_seconds,
            max_sessions=max_sessions,
        )

    @property
    def available(self) -> bool:
        return self._llm is not None

    @property
    def tickets(self) -> TicketStore:
        return self._tickets

    @property
    def profiles(self) -> tuple[AgentProfile, ...]:
        return tuple(self._profiles.values())

    def profile(self, agent_id: str) -> AgentProfile:
        profile = self._profiles.get(agent_id)
        if profile is None:
            raise UnknownAgentError(f"Unknown agent {agent_id!r}")
        return profile

    def greet(self, agent_id: str, conversation_id: str) -> str:
        """Start a new conversation and return the agent's opening line."""
        profile = self._scenario_profile(agent_id)
        session = self._sessions.get(agent_id, conversation_id, fresh=True).data
        if profile.greeting and profile.mode == "hotline":
            self._record(session, conversation_id, "", profile.greeting, [])
        return profile.greeting

    async def stream(
        self,
        agent_id: str,
        conversation_id: str,
        user_text: str,
        history: Sequence[Mapping[str, str]],
        *,
        fresh: bool,
    ) -> AsyncIterator[str | AgentActivity]:
        profile = self._scenario_profile(agent_id)
        if self._llm is None:
            raise UnknownAgentError("Scenario agents need a model that can call tools.")
        session = self._sessions.get(agent_id, conversation_id, fresh=fresh).data
        world = session.world
        world.state["turn"] = int(world.state.get("turn", 0) or 0) + 1
        recent = list(history)[-self._history_limit :] if self._history_limit else []
        messages: list[Mapping[str, object]] = [
            {"role": "system", "content": profile.system_prompt},
            *({"role": m["role"], "content": m["content"]} for m in recent),
            # Spoken digit runs become digits, so a misheard or 11-digit number
            # reaches the tool unchanged instead of being "fixed" by the model.
            {"role": "user", "content": _model_text(profile, user_text)},
        ]

        current_stage = [profile.plan(world.state).stage.name]

        def plan() -> RoundPlan:
            stage_plan = profile.plan(world.state)
            current_stage[0] = stage_plan.stage.name
            allowed = set(stage_plan.stage.tools)
            return RoundPlan(
                {
                    name: workflow
                    for name, workflow in session.workflows.items()
                    if workflow.tool.name in allowed
                },
                stage_plan.instructions,
                stage_plan.stage.tool_choice,
            )

        log_start = len(world.log)
        reply: list[str] = []
        try:
            async for item in run_tool_loop(
                self._llm,
                messages,
                plan=plan,
                language=profile.language or "vi",
                max_rounds=profile.max_rounds,
                timeout_seconds=self._tool_timeout_seconds,
                max_calls_per_round=profile.max_calls_per_round,
                # Payments and transfers must run in the order the model chose.
                concurrent=False,
                unavailable_note=_unavailable_note,
            ):
                if isinstance(item, ToolActivity):
                    tool = BY_FUNCTION_NAME.get(item.tool)
                    yield AgentActivity(
                        tool.name if tool else item.tool,
                        item.status,
                        item.summary,
                        current_stage[0],  # the stage the call was made in
                    )
                else:
                    reply.append(item)
                    yield item
        finally:
            # Also after barge-in: tools that ran have changed the app data.
            self._record(
                session,
                conversation_id,
                user_text,
                "".join(reply).strip(),
                world.log[log_start:],
            )

    def stage(self, agent_id: str, conversation_id: str) -> str:
        session = self._sessions.get(agent_id, conversation_id, fresh=False).data
        return session.profile.plan(session.world.state).stage.name

    def _scenario_profile(self, agent_id: str) -> AgentProfile:
        profile = self.profile(agent_id)
        if profile.scenario is None or profile.graph is None:
            raise UnknownAgentError(f"Agent {agent_id!r} is not a scenario agent")
        return profile

    def _new_session(self, agent_id: str) -> AgentSession:
        profile = self._scenario_profile(agent_id)
        assert profile.scenario is not None  # checked above
        world = profile.scenario.new_world()
        workflows: dict[str, AppToolWorkflow] = {}
        for name in profile.scenario.tool_names:
            tool = TOOLS[name]
            announcement = profile.announce(tool) if profile.announce else ""
            workflows[tool.function_name] = AppToolWorkflow(tool, world, announcement)
        return AgentSession(profile, world, workflows)

    def _record(
        self,
        session: AgentSession,
        conversation_id: str,
        request: str,
        reply: str,
        log: Sequence[Mapping[str, Any]],
    ) -> None:
        try:
            calls = [
                ToolRecord(
                    name=str(entry["tool"]),
                    arguments=dict(entry["arguments"]),
                    status="ok" if entry["ok"] else "error",
                    result_summary=str(entry["summary"]),
                    data=entry.get("data"),
                )
                for entry in log
            ]
            turn = TicketTurn(request, reply, turn_status(calls), calls)
            profile = session.profile
            scenario = profile.scenario
            assert scenario is not None
            if profile.mode == "hotline":
                if session.call_ticket is None:
                    session.call_ticket = self._tickets.open(
                        conversation_id=conversation_id,
                        agent_id=profile.id,
                        channel="hotline_198",
                        customer_id=scenario.customer_id,
                    )
                    session.ticket_ids.append(session.call_ticket.id)
                ticket = session.call_ticket
                ticket.turns.append(turn)
                fill_hotline_ticket(ticket, session.world.state)
            elif session.waiting_ticket is not None or calls:
                ticket = session.waiting_ticket
                if ticket is None:
                    ticket = self._tickets.open(
                        conversation_id=conversation_id,
                        agent_id=profile.id,
                        channel="voice",
                        customer_id=scenario.customer_id,
                    )
                    session.ticket_ids.append(ticket.id)
                ticket.turns.append(turn)
                fill_assistant_ticket(ticket)
                session.waiting_ticket = (
                    ticket if ticket.status == "waiting_customer" else None
                )
            else:
                return
            self._tickets.touch(ticket)
        except Exception:
            # A ticket bug must never break the spoken turn.
            logger.exception("Recording the agent ticket failed")


def _model_text(profile: AgentProfile, text: str) -> str:
    return spoken_digits_to_numbers(text) if profile.language == "vi" else text


def _unavailable_note(tool: str) -> str:
    return (
        f"Công cụ {tool} đang tạm lỗi. Xin lỗi ngắn gọn, nói là chưa làm được "
        "và đề nghị thử lại sau."
    )
