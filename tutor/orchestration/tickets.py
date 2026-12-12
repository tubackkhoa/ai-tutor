"""Tickets: the record of what a scenario agent did, kept in memory.

Following the reference flow:

- a hotline call is one ticket, open until the bot ends or transfers the call;
- an assistant request that called at least one tool is one ticket.

Each ticket keeps the turns (request, reply, tool calls with a short result)
and template fields derived from the tool calls, never from free model text.
Tickets hold simulated data only and are not written to disk; the newest
``max_tickets`` are kept.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from tutor.orchestration.apps.catalog import APPS, TOOLS

TicketStatus = Literal["open", "resolved", "escalated", "waiting_customer"]
STATUS_LABELS: dict[str, str] = {
    "open": "Đang mở",
    "resolved": "Đã xử lý",
    "escalated": "Đã chuyển ĐTV",
    "waiting_customer": "Chờ khách bổ sung",
}
MAX_TEXT_CHARS = 2_000

# Template per app, for assistant tickets (see the reference templates).
_APP_TEMPLATES = {
    "ewallet": "payment_topup",
    "bill_payment": "payment_topup",
    "banking": "finance",
    "gold_price": "finance",
    "subscriptions": "telecom_service_registration",
    "smart_home": "smart_home",
    "calendar": "planning",
    "reminders": "planning",
    "alarm": "planning",
    "tasks": "planning",
    "medication": "planning",
    "ride_hailing": "lifestyle",
    "food_delivery": "lifestyle",
    "maps": "lifestyle",
}
_TEMPLATE_CATEGORIES = {
    "telecom_4g_fault": "Viễn thông",
    "telecom_service_registration": "Viễn thông",
    "payment_topup": "Thanh toán",
    "finance": "Tài chính",
    "smart_home": "Nhà thông minh",
    "planning": "Lịch và nhắc việc",
    "lifestyle": "Đời sống",
    "general": "Chung",
}
_PAYMENT_TYPES = {
    "ewallet.topup_mobile": "nạp tiền điện thoại",
    "bill_payment.pay": "thanh toán hoá đơn",
    "bill_payment.schedule_autopay": "thanh toán hoá đơn",
    "ewallet.transfer": "chuyển tiền ví",
    "ewallet.pay_qr": "khác",
    "ewallet.get_balance": "tra cứu số dư ví",
    "bill_payment.list_bills": "tra cứu hoá đơn",
}
_REQUIRED_FIELDS = {
    "telecom_4g_fault": ("loai", "nguyen_nhan", "kiem_tra_da_lam"),
    "telecom_service_registration": ("service_name", "action"),
    "payment_topup": ("payment_type",),
}


@dataclass(slots=True)
class ToolRecord:
    name: str
    arguments: dict[str, Any]
    status: str  # "ok" or "error"
    result_summary: str
    # The tool's structured result (simulated data), used to fill ticket fields.
    data: Any = None

    @property
    def app_id(self) -> str:
        return self.name.split(".", 1)[0]

    @property
    def is_write(self) -> bool:
        tool = TOOLS.get(self.name)
        return tool is not None and tool.kind == "write"


@dataclass(slots=True)
class TicketTurn:
    request: str
    reply: str
    status: str
    tool_calls: list[ToolRecord] = field(default_factory=list)


@dataclass(slots=True)
class Ticket:
    id: str
    conversation_id: str
    agent_id: str
    channel: str
    customer_id: str
    template_id: str = "general"
    category: str = "Chung"
    description: str = ""
    resolution: str = ""
    outcome: str = ""
    status: TicketStatus = "open"
    assignee: str = "Bot"
    fields: dict[str, Any] = field(default_factory=dict)
    turns: list[TicketTurn] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    @property
    def tool_calls(self) -> list[ToolRecord]:
        return [call for turn in self.turns for call in turn.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "agent_id": self.agent_id,
            "channel": self.channel,
            "customer_id": self.customer_id,
            "template_id": self.template_id,
            "category": self.category,
            "description": self.description,
            "resolution": self.resolution,
            "outcome": self.outcome,
            "status": self.status,
            "status_label": STATUS_LABELS[self.status],
            "assignee": self.assignee,
            "fields": dict(self.fields),
            "attachments": {
                "turns": [
                    {
                        "request": turn.request,
                        "reply": turn.reply,
                        "status": turn.status,
                        "tool_calls": [
                            {
                                "name": call.name,
                                "arguments": call.arguments,
                                "status": call.status,
                                "result_summary": call.result_summary,
                            }
                            for call in turn.tool_calls
                        ],
                    }
                    for turn in self.turns
                ]
            },
            "validation_errors": list(self.validation_errors),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _now() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


def _clip(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_TEXT_CHARS else text[: MAX_TEXT_CHARS - 1] + "…"


class TicketStore:
    def __init__(
        self,
        *,
        max_tickets: int = 200,
        clock: Callable[[], str] = _now,
    ) -> None:
        self._tickets: OrderedDict[str, Ticket] = OrderedDict()
        self._max_tickets = max(1, max_tickets)
        self._clock = clock
        self._lock = threading.Lock()

    def open(
        self,
        *,
        conversation_id: str,
        agent_id: str,
        channel: str,
        customer_id: str,
    ) -> Ticket:
        now = self._clock()
        stamp = now[:10].replace("-", "")
        ticket = Ticket(
            id=f"TK-{stamp}-{uuid.uuid4().hex[:6].upper()}",
            conversation_id=conversation_id,
            agent_id=agent_id,
            channel=channel,
            customer_id=customer_id,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._tickets[ticket.id] = ticket
            while len(self._tickets) > self._max_tickets:
                self._tickets.popitem(last=False)
        return ticket

    def touch(self, ticket: Ticket) -> None:
        with self._lock:
            ticket.updated_at = self._clock()
            if ticket.id in self._tickets:
                self._tickets.move_to_end(ticket.id)

    def get(self, ticket_id: str) -> Ticket | None:
        with self._lock:
            return self._tickets.get(ticket_id)

    def list(self, *, agent_id: str | None = None, limit: int = 50) -> list[Ticket]:
        with self._lock:
            tickets = list(reversed(self._tickets.values()))
        if agent_id:
            tickets = [ticket for ticket in tickets if ticket.agent_id == agent_id]
        return tickets[: max(0, limit)]

    def clear(self) -> None:
        with self._lock:
            self._tickets.clear()


# --- filling tickets from tool calls ---------------------------------------------


def turn_status(calls: Sequence[ToolRecord]) -> str:
    if not calls:
        return "no_tools"
    return "ok" if any(call.status == "ok" for call in calls) else "error"


def fill_hotline_ticket(ticket: Ticket, state: Mapping[str, object]) -> None:
    """Template, fields, and status for a hotline call, from the call state."""
    classification = state.get("classification")
    classification = classification if isinstance(classification, dict) else {}
    nhom = str(classification.get("nhom", ""))
    the_loai = str(classification.get("the_loai", ""))
    lowered = f"{nhom} {the_loai}".lower()
    if "báo hỏng" in lowered and any(
        key in lowered for key in ("internet", "4g", "data", "5g")
    ):
        template = "telecom_4g_fault"
    elif "tư vấn" in lowered or "gói" in lowered:
        template = "telecom_service_registration"
    else:
        template = "general"
    calls = [call for call in ticket.tool_calls if call.status == "ok"]
    fields: dict[str, Any]
    if template == "telecom_4g_fault":
        checks = [
            f"{index}. {TOOLS[call.name].description.split(';')[0]}: {call.result_summary}"
            for index, call in enumerate(
                (c for c in calls if c.app_id == "tra_cuu"), start=1
            )
        ]
        fields = {
            "nhom": nhom,
            "the_loai": the_loai,
            "loai": classification.get("loai", ""),
            "goi_dang_dung": state.get("current_package", ""),
            "nguyen_nhan": state.get("closure_cause", ""),
            "kiem_tra_da_lam": " ".join(checks),
        }
    elif template == "telecom_service_registration":
        codes = [
            str(call.arguments.get("code"))
            for call in calls
            if call.name == "tra_cuu.package_info" and call.arguments.get("code")
        ]
        fields = {
            "service_name": ", ".join(codes) or the_loai,
            "action": "tra cứu",
            "price": "",
            "effective_from": "",
        }
    else:
        fields = {"apps": sorted({call.app_id for call in calls}) or ["tiep_nhan"]}
    ticket.template_id = template
    ticket.category = _TEMPLATE_CATEGORIES[template]
    ticket.fields = fields
    closure = state.get("closure")
    if closure == "escalated":
        ticket.status = "escalated"
        ticket.assignee = "Điện thoại viên"
        ticket.resolution = f"Chuyển điện thoại viên: {state.get('closure_reason', '')}"
    elif closure == "resolved":
        ticket.status = "resolved"
        ticket.assignee = "Bot, không có ĐTV"
        ticket.outcome = str(state.get("closure_outcome", ""))
        ticket.resolution = "Bot đã kiểm tra: " + "; ".join(
            call.result_summary for call in calls if call.app_id == "tra_cuu"
        )
    else:
        ticket.status = "open"
    # Escalated calls go to an agent who completes the fields.
    ticket.validation_errors = (
        _missing(template, fields) if closure == "resolved" else []
    )
    first_request = next((turn.request for turn in ticket.turns if turn.request), "")
    ticket.description = _clip(first_request)


def fill_assistant_ticket(ticket: Ticket) -> None:
    """Template, fields, and status for one assistant request (all its turns)."""
    turns = ticket.turns
    calls = [call for turn in turns for call in turn.tool_calls]
    if not turns or not calls:
        return
    ok_calls = [call for call in calls if call.status == "ok"]
    lead = next(
        (call for call in calls if call.is_write),
        next(
            (
                call
                for call in calls
                if _APP_TEMPLATES.get(call.app_id, "general") != "general"
            ),
            calls[0],
        ),
    )
    template = _APP_TEMPLATES.get(lead.app_id, "general")
    fields: dict[str, Any] = {}
    if template == "payment_topup":
        fields = _payment_fields(calls)
    elif template == "finance":
        fields = _finance_fields(calls)
    elif template == "telecom_service_registration":
        fields = _subscription_fields(calls)
    else:
        fields = {
            "apps": sorted({APPS[call.app_id].name for call in calls}),
            "actions": [call.result_summary for call in ok_calls if call.is_write],
        }
    last = turns[-1]
    ticket.template_id = template
    ticket.category = _TEMPLATE_CATEGORIES[template]
    ticket.fields = fields
    ticket.description = _clip(turns[0].request)
    ticket.resolution = _clip(last.reply)
    ticket.outcome = "; ".join(
        call.result_summary for call in ok_calls if call.is_write
    )
    ticket.status = "waiting_customer" if awaits_customer(last) else "resolved"
    ticket.assignee = "Bot"
    ticket.validation_errors = _missing(template, fields)


def awaits_customer(turn: TicketTurn) -> bool:
    """The request is not finished: a step was refused, or nothing was done
    yet and the reply asks the user something (a confirmation, a missing value).
    """
    if any(call.is_write and call.status == "ok" for call in turn.tool_calls):
        return False
    if any(call.status == "error" for call in turn.tool_calls):
        return True
    return "?" in turn.reply


def _missing(template: str, fields: Mapping[str, Any]) -> list[str]:
    return [
        f"Thiếu trường bắt buộc: {name}"
        for name in _REQUIRED_FIELDS.get(template, ())
        if not fields.get(name)
    ]


def _payment_fields(calls: Sequence[ToolRecord]) -> dict[str, Any]:
    payments = [call for call in calls if call.name in _PAYMENT_TYPES]
    lead = next(
        (call for call in payments if call.is_write), payments[0] if payments else None
    )
    if lead is None:
        return {"payment_type": "khác"}
    args = lead.arguments
    source = args.get("source")
    data = lead.data if isinstance(lead.data, dict) else {}
    return {
        "payment_type": _PAYMENT_TYPES[lead.name],
        "amount": args.get("amount") or data.get("amount", ""),
        "beneficiary": args.get("phone")
        or args.get("contact_id")
        or args.get("bill_id", ""),
        "funding_source": {"bank": "ngân hàng", "ewallet": "ví điện tử"}.get(
            str(source), "ví điện tử" if lead.app_id == "ewallet" else ""
        ),
        "reference": lead.result_summary,
    }


def _finance_fields(calls: Sequence[ToolRecord]) -> dict[str, Any]:
    names = {call.name for call in calls}
    if "banking.transfer" in names:
        operation = "chuyển khoản"
    elif "banking.list_transactions" in names:
        operation = "lịch sử giao dịch"
    elif "gold_price.get_price" in names:
        operation = "tra cứu tỷ giá / giá vàng"
    elif "banking.get_balance" in names:
        operation = "tra cứu số dư"
    else:
        operation = "khác"
    lead = next((call for call in calls if call.is_write), calls[0])
    return {
        "operation": operation,
        "amount": lead.arguments.get("amount", ""),
        "beneficiary": lead.arguments.get("beneficiary_id", ""),
        "reference": lead.result_summary,
    }


def _subscription_fields(calls: Sequence[ToolRecord]) -> dict[str, Any]:
    cancels = [call for call in calls if call.name == "subscriptions.cancel"]
    if cancels:
        lead = cancels[0]
        return {
            "service_name": lead.result_summary,
            "action": "huỷ",
            "price": "",
            "effective_from": "",
        }
    return {
        "service_name": "Gói đăng ký",
        "action": "tra cứu",
        "price": "",
        "effective_from": "",
    }
