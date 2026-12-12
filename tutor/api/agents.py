"""Voice-agent picker and ticket routes (scenario agents use simulated data)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from tutor.orchestration.profiles import DORA_PROFILE
from tutor.orchestration.runtime import AgentRuntime

router = APIRouter()


def _runtime(request: Request) -> AgentRuntime | None:
    return getattr(request.app.state, "agent_runtime", None)


@router.get("/api/agents")
def list_agents(request: Request) -> dict[str, object]:
    runtime = _runtime(request)
    profiles = runtime.profiles if runtime is not None else (DORA_PROFILE,)
    return {
        "default": DORA_PROFILE.id,
        "scenario_agents_available": bool(runtime and runtime.available),
        "agents": [profile.public() for profile in profiles],
    }


@router.get("/api/tickets")
def list_tickets(
    request: Request,
    agent_id: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, object]:
    runtime = _runtime(request)
    if runtime is None:
        return {"tickets": []}
    tickets = runtime.tickets.list(agent_id=agent_id, limit=limit)
    return {"tickets": [ticket.to_dict() for ticket in tickets]}


@router.get("/api/tickets/{ticket_id}")
def get_ticket(request: Request, ticket_id: str) -> dict[str, object]:
    runtime = _runtime(request)
    ticket = runtime.tickets.get(ticket_id) if runtime is not None else None
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket.to_dict()


@router.delete("/api/tickets")
def clear_tickets(request: Request) -> dict[str, bool]:
    runtime = _runtime(request)
    if runtime is not None:
        runtime.tickets.clear()
    return {"ok": True}
