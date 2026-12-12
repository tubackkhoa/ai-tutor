"""Simulated app backends for scenario agents (in memory, per session).

Every result starts with a one-line Vietnamese summary (shown in the activity
panel) followed by JSON data for the model. Rules live here, not in prompts:
lookups need a verified caller, payments need enough balance, phone numbers
must be valid. A refused call raises ``WorkflowInputError`` with a message
the model can act on (ask again, pick another source, transfer).

All data is fictional demo data; nothing here touches a real account.
"""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta
from typing import Any

from tutor.orchestration.apps.catalog import TOOLS
from tutor.orchestration.workflow import WorkflowInputError

Handler = Callable[["MockWorld", Mapping[str, Any]], tuple[str, object]]
_HANDLERS: dict[str, Handler] = {}
MAX_VERIFY_ATTEMPTS = 2


def handles(name: str) -> Callable[[Handler], Handler]:
    if name not in TOOLS:
        raise KeyError(f"Unknown tool {name}")

    def register(function: Handler) -> Handler:
        _HANDLERS[name] = function
        return function

    return register


class MockWorld:
    """One scenario's app data plus the flow state the stage graph reads."""

    def __init__(self, data: Mapping[str, Any], *, now: datetime) -> None:
        self.data: dict[str, Any] = copy.deepcopy(dict(data))
        self.now = now
        self.state: dict[str, object] = {
            "turn": 0,
            "classified": False,
            "verified": False,
            "verify_attempts": 0,
            "call_closed": False,
        }
        self.log: list[dict[str, object]] = []
        self._counters: dict[str, int] = {}

    def call(self, tool: str, arguments: Mapping[str, Any]) -> str:
        handler = _HANDLERS.get(tool)
        if handler is None:
            raise WorkflowInputError(f"Công cụ {tool} chưa được hỗ trợ.")
        try:
            summary, payload = handler(self, arguments)
        except WorkflowInputError as exc:
            self.log.append(
                {
                    "tool": tool,
                    "arguments": dict(arguments),
                    "ok": False,
                    "summary": str(exc),
                }
            )
            raise
        self.log.append(
            {
                "tool": tool,
                "arguments": dict(arguments),
                "ok": True,
                "summary": summary,
                "data": payload,
            }
        )
        return f"{summary}\n{json.dumps(payload, ensure_ascii=False)}"

    def next_id(self, prefix: str) -> str:
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        return f"{prefix}_{self._counters[prefix]:02d}"

    @property
    def today(self) -> date:
        return self.now.date()


# --- helpers ----------------------------------------------------------------


def vnd(amount: int) -> str:
    return f"{amount:,}".replace(",", ".") + " đ"


def fold(text: object) -> str:
    """Lowercase without Vietnamese diacritics, for forgiving search."""
    value = unicodedata.normalize("NFD", str(text or "").lower()).replace("đ", "d")
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def _matches(query: str, *fields: object) -> bool:
    haystack = " ".join(fold(field) for field in fields)
    needle = fold(query).strip()
    if not needle:
        return True
    return needle in haystack or all(token in haystack for token in needle.split())


def _phone(value: object) -> str:
    digits = re.sub(r"\D", "", str(value or ""))
    if digits.startswith("84") and len(digits) == 11:
        digits = "0" + digits[2:]
    if not re.fullmatch(r"0\d{9}", digits):
        raise WorkflowInputError(
            f"Số điện thoại '{value}' không hợp lệ: cần đúng 10 chữ số bắt đầu "
            "bằng 0. Hãy đọc lại số cho khách và hỏi lại."
        )
    return digits


def _amount(value: object) -> int:
    try:
        amount = int(value)
    except (TypeError, ValueError):
        raise WorkflowInputError("Số tiền không hợp lệ; hãy hỏi lại số tiền.") from None
    if amount <= 0:
        raise WorkflowInputError("Số tiền phải lớn hơn 0.")
    return amount


def _required(arguments: Mapping[str, Any], *names: str) -> None:
    missing = [name for name in names if not arguments.get(name)]
    if missing:
        raise WorkflowInputError(
            "Thiếu thông tin: " + ", ".join(missing) + ". Hãy hỏi khách."
        )


def _find(
    items: list[dict[str, Any]], key: str, value: object, label: str
) -> dict[str, Any]:
    for item in items:
        if item.get(key) == value:
            return item
    raise WorkflowInputError(f"Không tìm thấy {label} '{value}'. Hãy tra cứu lại.")


def _contact_target(
    world: MockWorld, arguments: Mapping[str, Any], phone_key: str
) -> tuple[str, str]:
    """(display name, phone) from contact_id or a phone number."""
    if arguments.get("contact_id"):
        contact = _find(
            world.data["contacts"], "id", arguments["contact_id"], "liên hệ"
        )
        return contact["name"], contact["phone"]
    if arguments.get(phone_key):
        phone = _phone(arguments[phone_key])
        for contact in world.data["contacts"]:
            if contact["phone"] == phone:
                return contact["name"], phone
        return phone, phone
    raise WorkflowInputError(
        f"Cần contact_id (tìm bằng contacts.search) hoặc {phone_key}."
    )


def _debit_wallet(world: MockWorld, amount: int, kind: str, detail: str) -> int:
    wallet = world.data["ewallet"]
    if amount > wallet["balance"]:
        raise WorkflowInputError(
            f"Ví điện tử không đủ tiền: còn {vnd(wallet['balance'])}, cần "
            f"{vnd(amount)}. Hãy báo khách hoặc dùng nguồn tiền khác nếu khách đồng ý."
        )
    wallet["balance"] -= amount
    transaction = {
        "id": world.next_id("tx"),
        "type": kind,
        "detail": detail,
        "amount": -amount,
    }
    wallet.setdefault("transactions", []).append(transaction)
    return wallet["balance"]


def _bank_account(world: MockWorld, account_id: object = None) -> dict[str, Any]:
    accounts = world.data["bank"]["accounts"]
    if account_id:
        return _find(accounts, "id", account_id, "tài khoản")
    return accounts[0]


def _debit_bank(
    world: MockWorld, account: dict[str, Any], amount: int, detail: str
) -> int:
    if amount > account["balance"]:
        raise WorkflowInputError(
            f"Tài khoản {account['name']} không đủ: còn {vnd(account['balance'])}, cần {vnd(amount)}."
        )
    account["balance"] -= amount
    world.data["bank"].setdefault("transactions", []).append(
        {
            "id": world.next_id("bk"),
            "account_id": account["id"],
            "detail": detail,
            "amount": -amount,
            "date": world.today.isoformat(),
        }
    )
    return account["balance"]


def _require_verified(world: MockWorld) -> None:
    if not world.state.get("verified"):
        raise WorkflowInputError(
            "Cần xác thực chủ thuê bao trước (tra_cuu.verify_identity với 4 số "
            "cuối giấy tờ)."
        )


# --- tổng đài 198 --------------------------------------------------------------


@handles("tiep_nhan.classify")
def _classify(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "nhom", "the_loai", "loai")
    world.state["classified"] = True
    world.state["classification"] = {
        "nhom": a["nhom"],
        "the_loai": a["the_loai"],
        "loai": a["loai"],
    }
    return f"Đã phân loại: {a['nhom']} → {a['the_loai']} → {a['loai']}", {"ok": True}


@handles("tiep_nhan.transfer_to_agent")
def _transfer(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    world.state.update(
        call_closed=True, closure="escalated", closure_reason=a.get("ly_do") or ""
    )
    return "Đã chuyển điện thoại viên kèm ticket đang điền", {"ok": True}


@handles("tiep_nhan.end_call")
def _end_call(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    world.state.update(
        call_closed=True,
        closure="resolved",
        closure_cause=a.get("nguyen_nhan") or "",
        closure_outcome=a.get("ket_qua") or "",
    )
    return "Cuộc gọi kết thúc, ticket được chốt", {"ok": True}


@handles("tra_cuu.verify_identity")
def _verify(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    if world.state.get("verified"):
        return "Đã xác thực từ trước", {"verified": True}
    digits = re.sub(r"\D", "", str(a.get("id_last4", "")))
    if len(digits) != 4:
        raise WorkflowInputError(
            f"Khách mới đọc {len(digits)} chữ số; cần đủ 4 chữ số cuối giấy tờ. "
            "Lần này không tính là một lần thử."
        )
    if int(world.state.get("verify_attempts", 0)) >= MAX_VERIFY_ATTEMPTS:
        raise WorkflowInputError(
            "Đã sai 2 lần, không xác thực thêm: chuyển điện thoại viên."
        )
    attempts = int(world.state.get("verify_attempts", 0)) + 1
    world.state["verify_attempts"] = attempts
    if digits == world.data["subscriber"]["id_last4"]:
        world.state["verified"] = True
        world.state["verified_turn"] = world.state.get("turn", 0)
        return "Khớp thông tin chủ thuê bao", {"verified": True}
    remaining = max(0, MAX_VERIFY_ATTEMPTS - attempts)
    note = (
        "Không khớp, mời khách đọc lại 4 số cuối giấy tờ một lần nữa"
        if remaining
        else "Không khớp lần thứ hai: không đọc thông tin thuê bao, chuyển điện thoại viên"
    )
    return note, {"verified": False, "remaining_attempts": remaining}


@handles("tra_cuu.subscriber_status")
def _subscriber(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _require_verified(world)
    s = world.data["subscriber"]
    view = {k: s[k] for k in ("phone_number", "subscriber_type", "line_status")}
    return f"{s['subscriber_type']}, {s['line_status']}", view


@handles("tra_cuu.area_status")
def _area(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _require_verified(world)
    area = world.data["area"]
    return f"{area['area']}: trạm {area['station_status']}, {area['incidents']}", area


@handles("tra_cuu.data_usage")
def _data_usage(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _require_verified(world)
    usage = world.data["data_usage"]
    world.state["current_package"] = usage["package"]["code"]
    return (
        f"Gói {usage['package']['code']}: hôm nay dùng {usage['used_today']}/{usage['daily_quota']}",
        usage,
    )


@handles("tra_cuu.addon_offers")
def _addons(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _require_verified(world)
    spec = world.data["addon_offers"]
    by_code = {p["code"]: p for p in world.data["packages"]}
    offers = [by_code[code] for code in spec["codes"]]
    payload = {
        "recommended": spec["recommended"],
        "reason": spec["reason"],
        "slow_reading": spec["slow_reading"],
        "offers": offers,
    }
    return f"{len(offers)} gói mua thêm, gợi ý {spec['recommended']}", payload


@handles("tra_cuu.package_info")
def _package_info(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "code")
    code = fold(a["code"]).replace(" ", "").replace("-", "").upper()
    for package in world.data["packages"]:
        if package["code"].upper() == code:
            return (
                f"Gói {package['code']}: {vnd(package['price_vnd'])}, {package['validity']}",
                package,
            )
    raise WorkflowInputError(f"Không có gói mã '{a['code']}'. Hãy hỏi lại mã gói.")


@handles("tra_cuu.list_packages")
def _list_packages(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    group = a.get("nhom") or "tat_ca"
    rows = [
        {k: p[k] for k in ("code", "price_vnd", "validity", "data")}
        for p in world.data["packages"]
        if p["open_for_registration"] and (group == "tat_ca" or group in p["groups"])
    ]
    return f"{len(rows)} gói nhóm {group} đang mở đăng ký", rows


# --- contacts, messaging, calls --------------------------------------------------


@handles("contacts.search")
def _contacts_search(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    query = str(a.get("query") or "")
    found = [
        c
        for c in world.data["contacts"]
        if _matches(query, c["name"], c.get("relationship"), c["phone"])
    ]
    if not found:
        return "Không có kết quả", []
    return f"{len(found)} liên hệ: " + ", ".join(c["name"] for c in found[:5]), found


@handles("contacts.get")
def _contacts_get(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    contact = _find(world.data["contacts"], "id", a.get("contact_id"), "liên hệ")
    return f"{contact['name']} · {contact['phone']}", contact


@handles("contacts.update")
def _contacts_update(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    contact = _find(world.data["contacts"], "id", a.get("contact_id"), "liên hệ")
    if not a.get("phone") and not a.get("email"):
        raise WorkflowInputError("Cần số điện thoại hoặc email mới.")
    if a.get("phone"):
        contact["phone"] = _phone(a["phone"])
    if a.get("email"):
        contact["email"] = str(a["email"]).strip()
    return f"Đã cập nhật {contact['name']}: {contact['phone']}", contact


@handles("sms.send")
def _sms_send(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "content")
    name, phone = _contact_target(world, a, "phone_number")
    message = {
        "id": world.next_id("sms"),
        "to": name,
        "phone": phone,
        "content": a["content"],
        "at": world.now.isoformat(),
    }
    world.data.setdefault("sms_sent", []).append(message)
    return f"Đã gửi SMS cho {name}", message


@handles("sms.read_recent")
def _sms_recent(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    messages = world.data.get("sms_inbox", [])[: int(a.get("limit") or 5)]
    return f"{len(messages)} tin nhắn gần đây", messages


@handles("phone.call")
def _phone_call(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    name, phone = _contact_target(world, a, "phone_number")
    return f"Đang gọi {name}", {"calling": name, "phone": phone}


@handles("phone.recent_calls")
def _recent_calls(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    calls = world.data.get("calls", [])
    if a.get("missed_only"):
        calls = [c for c in calls if c.get("missed")]
    return f"{len(calls)} cuộc gọi gần đây", calls


@handles("chat_ott.list_chats")
def _list_chats(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    chats = [{k: c[k] for k in ("id", "name", "type")} for c in world.data["chats"]]
    return f"{len(chats)} cuộc trò chuyện", chats


@handles("chat_ott.read_chat")
def _read_chat(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    chat = _find(world.data["chats"], "id", a.get("chat_id"), "cuộc trò chuyện")
    return f"{len(chat['messages'])} tin trong {chat['name']}", chat["messages"][-10:]


@handles("chat_ott.send_message")
def _chat_send(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "content")
    chat = _find(world.data["chats"], "id", a.get("chat_id"), "cuộc trò chuyện")
    message = {"from": "me", "content": a["content"], "at": world.now.isoformat()}
    chat["messages"].append(message)
    return f"Đã gửi tin cho {chat['name']}", {"chat": chat["name"], **message}


@handles("chat_ott.send_location")
def _chat_location(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    chat = _find(world.data["chats"], "id", a.get("chat_id"), "cuộc trò chuyện")
    chat["messages"].append(
        {"from": "me", "content": "[vị trí hiện tại]", "at": world.now.isoformat()}
    )
    return f"Đã gửi vị trí cho {chat['name']}", {"chat": chat["name"]}


@handles("chat_ott.call")
def _chat_call(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    chat = _find(world.data["chats"], "id", a.get("chat_id"), "cuộc trò chuyện")
    kind = "video" if a.get("video") else "thoại"
    return f"Đang gọi {kind} {chat['name']}", {"chat": chat["name"], "type": kind}


@handles("email.list")
def _email_list(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    emails = [e for e in world.data["emails"] if not e.get("archived")]
    if a.get("unread_only"):
        emails = [e for e in emails if e.get("unread")]
    rows = [
        {k: e[k] for k in ("id", "from", "subject", "at", "unread")} for e in emails
    ]
    return f"{len(rows)} email", rows


@handles("email.read")
def _email_read(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    email = _find(world.data["emails"], "id", a.get("email_id"), "email")
    email["unread"] = False
    return f"Email: {email['subject']}", email


def _compose(world: MockWorld, a: Mapping[str, Any], folder: str) -> dict[str, Any]:
    _required(a, "to", "subject", "body")
    if "@" not in str(a["to"]):
        raise WorkflowInputError("Địa chỉ email người nhận không hợp lệ.")
    message = {
        "id": world.next_id("mail"),
        "to": a["to"],
        "subject": a["subject"],
        "body": a["body"],
        "folder": folder,
    }
    world.data.setdefault("emails_out", []).append(message)
    return message


@handles("email.send")
def _email_send(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    message = _compose(world, a, "sent")
    return f"Đã gửi email tới {message['to']}", message


@handles("email.create_draft")
def _email_draft(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    message = _compose(world, a, "drafts")
    return f"Đã lưu nháp gửi {message['to']}", message


@handles("email.reply")
def _email_reply(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "body")
    email = _find(world.data["emails"], "id", a.get("email_id"), "email")
    reply = {
        "id": world.next_id("mail"),
        "to": email["from"],
        "subject": "Re: " + email["subject"],
        "body": a["body"],
        "folder": "sent",
    }
    world.data.setdefault("emails_out", []).append(reply)
    return f"Đã trả lời {email['from']}", reply


@handles("email.archive")
def _email_archive(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    email = _find(world.data["emails"], "id", a.get("email_id"), "email")
    email["archived"] = True
    return f"Đã lưu trữ email '{email['subject']}'", {"id": email["id"]}


# --- money ---------------------------------------------------------------------------


@handles("ewallet.get_balance")
def _wallet_balance(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    balance = world.data["ewallet"]["balance"]
    return f"Số dư ví {vnd(balance)}", {"balance": balance}


@handles("ewallet.transfer")
def _wallet_transfer(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    amount = _amount(a.get("amount"))
    name, phone = _contact_target(world, a, "phone")
    balance = _debit_wallet(world, amount, "transfer", f"{name} {phone}")
    return f"Đã chuyển {vnd(amount)} cho {name}. Số dư ví {vnd(balance)}", {
        "to": name,
        "phone": phone,
        "amount": amount,
        "note": a.get("note"),
        "balance": balance,
    }


@handles("ewallet.topup_mobile")
def _wallet_topup(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    amount = _amount(a.get("amount"))
    phone = _phone(a.get("phone"))
    balance = _debit_wallet(world, amount, "topup_mobile", phone)
    return f"Đã nạp {vnd(amount)} cho {phone}. Số dư ví {vnd(balance)}", {
        "phone": phone,
        "amount": amount,
        "balance": balance,
    }


@handles("ewallet.pay_qr")
def _wallet_qr(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    amount = _amount(a.get("amount"))
    merchant = _find(
        world.data["restaurants"], "merchant_id", a.get("merchant_id"), "merchant"
    )
    balance = _debit_wallet(world, amount, "pay_qr", merchant["name"])
    return f"Đã thanh toán {vnd(amount)} cho {merchant['name']}", {
        "merchant": merchant["name"],
        "amount": amount,
        "balance": balance,
    }


@handles("banking.get_balance")
def _bank_balance(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    accounts = world.data["bank"]["accounts"]
    return "; ".join(f"{x['name']} {vnd(x['balance'])}" for x in accounts), accounts


@handles("banking.list_transactions")
def _bank_transactions(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    rows = world.data["bank"].get("transactions", [])[-int(a.get("limit") or 5) :]
    return f"{len(rows)} giao dịch gần đây", rows


@handles("banking.list_beneficiaries")
def _bank_beneficiaries(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    rows = world.data["bank"]["beneficiaries"]
    return f"{len(rows)} người thụ hưởng", rows


@handles("banking.transfer")
def _bank_transfer(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    amount = _amount(a.get("amount"))
    beneficiary = _find(
        world.data["bank"]["beneficiaries"],
        "id",
        a.get("beneficiary_id"),
        "người thụ hưởng",
    )
    account = _bank_account(world)
    balance = _debit_bank(world, account, amount, f"Chuyển cho {beneficiary['name']}")
    return f"Đã chuyển {vnd(amount)} cho {beneficiary['name']}", {
        "to": beneficiary["name"],
        "amount": amount,
        "balance": balance,
    }


@handles("banking.open_savings")
def _bank_savings(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    amount = _amount(a.get("amount"))
    months = int(a.get("term_months") or 0)
    if months < 1:
        raise WorkflowInputError("Cần kỳ hạn gửi (số tháng).")
    account = _bank_account(world)
    balance = _debit_bank(world, account, amount, f"Gửi tiết kiệm {months} tháng")
    rate = world.data["bank"].get("savings_rates", {}).get(str(months), 4.5)
    return f"Đã gửi tiết kiệm {vnd(amount)} kỳ hạn {months} tháng, lãi {rate}%/năm", {
        "amount": amount,
        "term_months": months,
        "rate_percent": rate,
        "balance": balance,
    }


@handles("bill_payment.list_bills")
def _bills(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    unpaid = [b for b in world.data["bills"] if b["status"] == "unpaid"]
    return f"{len(unpaid)} hoá đơn chưa thanh toán", unpaid


@handles("bill_payment.pay")
def _bill_pay(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    bill = _find(world.data["bills"], "id", a.get("bill_id"), "hoá đơn")
    if bill["status"] != "unpaid":
        raise WorkflowInputError(f"Hoá đơn {bill['id']} đã được thanh toán rồi.")
    detail = f"{bill['type']} {bill['provider']} {bill['period']}"
    if a.get("source") == "bank":
        account = _bank_account(world, a.get("account_id"))
        balance = _debit_bank(world, account, bill["amount"], detail)
        source = account["name"]
    elif a.get("source") == "ewallet":
        balance = _debit_wallet(world, bill["amount"], "bill", detail)
        source = "Ví điện tử"
    else:
        raise WorkflowInputError("Cần chọn nguồn tiền: ewallet hoặc bank.")
    bill["status"] = "paid"
    return f"Đã thanh toán {detail} {vnd(bill['amount'])} bằng {source}", {
        "bill_id": bill["id"],
        "amount": bill["amount"],
        "source": source,
        "balance_after": balance,
    }


@handles("bill_payment.schedule_autopay")
def _bill_autopay(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    bill = _find(world.data["bills"], "id", a.get("bill_id"), "hoá đơn")
    if a.get("source") not in ("ewallet", "bank"):
        raise WorkflowInputError("Cần chọn nguồn tiền: ewallet hoặc bank.")
    bill["autopay"] = a["source"]
    return f"Đã bật tự động thanh toán {bill['type']}", {
        "bill_id": bill["id"],
        "source": a["source"],
    }


@handles("subscriptions.list")
def _subscriptions(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    rows = world.data["subscriptions"]
    names = ", ".join(row["name"] for row in rows[:3])
    more = f" (+{len(rows) - 3})" if len(rows) > 3 else ""
    return f"{len(rows)} gói: {names}{more}", rows


@handles("subscriptions.cancel")
def _subscription_cancel(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(
        world.data["subscriptions"], "id", a.get("subscription_id"), "gói đăng ký"
    )
    if row["status"] == "cancelled":
        raise WorkflowInputError(f"Gói {row['name']} đã huỷ trước đó.")
    row["status"] = "cancelled"
    return f"Đã huỷ gói {row['name']}, không gia hạn ngày {row['next_renewal']}", row


@handles("gold_price.get_price")
def _gold(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    kind = a.get("type") or "sjc"
    price = world.data["gold_price"].get(kind)
    if price is None:
        raise WorkflowInputError("Loại vàng chỉ có: sjc, ring, world.")
    return f"Giá vàng {kind}", {"type": kind, **price}


# --- planning ------------------------------------------------------------------------


def _parse_date(value: object, label: str) -> date:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        raise WorkflowInputError(f"{label} phải có dạng YYYY-MM-DD.") from None


@handles("calendar.list_events")
def _events(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    start = (
        _parse_date(a["start_date"], "start_date")
        if a.get("start_date")
        else world.today
    )
    end = (
        _parse_date(a["end_date"], "end_date")
        if a.get("end_date")
        else start + timedelta(days=30)
    )
    rows = [
        e
        for e in world.data["events"]
        if not e.get("cancelled")
        and start <= date.fromisoformat(e["start"][:10]) <= end
    ]
    return f"{len(rows)} sự kiện từ {start.isoformat()} đến {end.isoformat()}", rows


@handles("calendar.create_event")
def _event_create(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "title", "start")
    event = {
        "id": world.next_id("ev"),
        "title": a["title"],
        "start": a["start"],
        "end": a.get("end"),
        "location": a.get("location"),
    }
    world.data["events"].append(event)
    return f"Đã tạo sự kiện '{a['title']}' lúc {a['start']}", event


@handles("calendar.update_event")
def _event_update(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    event = _find(world.data["events"], "id", a.get("event_id"), "sự kiện")
    for key in ("title", "start", "end", "location"):
        if a.get(key):
            event[key] = a[key]
    return f"Đã sửa sự kiện '{event['title']}'", event


@handles("calendar.cancel_event")
def _event_cancel(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    event = _find(world.data["events"], "id", a.get("event_id"), "sự kiện")
    event["cancelled"] = True
    return f"Đã huỷ sự kiện '{event['title']}'", {"id": event["id"]}


def _simple_list(key: str, label: str) -> Handler:
    def handler(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
        rows = [row for row in world.data[key] if not row.get("deleted")]
        return f"{len(rows)} {label}", rows

    return handler


for _name, _key, _label in (
    ("reminders.list", "reminders", "nhắc việc"),
    ("alarm.list", "alarms", "báo thức"),
    ("tasks.list", "tasks", "việc"),
    ("medication.list", "medications", "lịch thuốc"),
):
    _HANDLERS[_name] = _simple_list(_key, _label)


@handles("reminders.create")
def _reminder_create(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "title")
    row = {
        "id": world.next_id("rem"),
        "title": a["title"],
        "time": a.get("time"),
        "location": a.get("location"),
        "done": False,
    }
    world.data["reminders"].append(row)
    return f"Đã tạo nhắc việc '{a['title']}'", row


@handles("reminders.complete")
def _reminder_done(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(world.data["reminders"], "id", a.get("reminder_id"), "nhắc việc")
    row["done"] = True
    return f"Đã đánh dấu xong '{row['title']}'", row


@handles("reminders.delete")
def _reminder_delete(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(world.data["reminders"], "id", a.get("reminder_id"), "nhắc việc")
    row["deleted"] = True
    return f"Đã xoá nhắc việc '{row['title']}'", {"id": row["id"]}


def _clock(value: object) -> str:
    text = str(value or "").strip()
    if not re.fullmatch(r"([01]?\d|2[0-3]):[0-5]\d", text):
        raise WorkflowInputError("Giờ phải có dạng HH:MM, ví dụ 06:30.")
    hours, minutes = text.split(":")
    return f"{int(hours):02d}:{minutes}"


@handles("alarm.create")
def _alarm_create(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = {
        "id": world.next_id("al"),
        "time": _clock(a.get("time")),
        "label": a.get("label"),
        "repeat": a.get("repeat"),
        "enabled": True,
    }
    world.data["alarms"].append(row)
    return f"Đã đặt báo thức {row['time']}", row


@handles("alarm.update")
def _alarm_update(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(world.data["alarms"], "id", a.get("alarm_id"), "báo thức")
    if a.get("time"):
        row["time"] = _clock(a["time"])
    if a.get("label"):
        row["label"] = a["label"]
    return f"Đã sửa báo thức thành {row['time']}", row


@handles("alarm.delete")
def _alarm_delete(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(world.data["alarms"], "id", a.get("alarm_id"), "báo thức")
    row["deleted"] = True
    return f"Đã xoá báo thức {row['time']}", {"id": row["id"]}


@handles("tasks.add")
def _task_add(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "title")
    due = _parse_date(a["due"], "due").isoformat() if a.get("due") else None
    row = {"id": world.next_id("task"), "title": a["title"], "due": due, "done": False}
    world.data["tasks"].append(row)
    return f"Đã thêm việc '{a['title']}'", row


@handles("tasks.complete")
def _task_done(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(world.data["tasks"], "id", a.get("task_id"), "việc")
    row["done"] = True
    return f"Đã hoàn thành '{row['title']}'", row


@handles("medication.add")
def _med_add(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "name", "time")
    row = {
        "id": world.next_id("med"),
        "name": a["name"],
        "time": _clock(a["time"]),
        "dosage": a.get("dosage"),
        "taken_today": False,
    }
    world.data["medications"].append(row)
    return f"Đã thêm nhắc uống {a['name']} lúc {row['time']}", row


@handles("medication.log_taken")
def _med_taken(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(world.data["medications"], "id", a.get("medication_id"), "thuốc")
    row["taken_today"] = True
    return f"Đã ghi uống {row['name']}", row


@handles("medication.remove")
def _med_remove(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    row = _find(world.data["medications"], "id", a.get("medication_id"), "thuốc")
    row["deleted"] = True
    return f"Đã xoá lịch thuốc {row['name']}", {"id": row["id"]}


# --- mobility, food, places ----------------------------------------------------------


def _place(world: MockWorld, query: object) -> dict[str, Any] | None:
    for place in world.data["places"]:
        if place["id"] == query or _matches(
            str(query), place["name"], place.get("address")
        ):
            return place
    return None


@handles("maps.search_place")
def _maps_search(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "query")
    tokens = fold(a["query"]).split()
    rows = [
        p
        for p in world.data["places"]
        if any(
            t
            in fold(
                " ".join(
                    str(p.get(k, ""))
                    for k in ("name", "type", "description", "address")
                )
            )
            for t in tokens
        )
    ]
    rows.sort(key=lambda p: p.get("distance_km", 99))
    return f"{len(rows)} địa điểm", rows[:5]


@handles("maps.get_route")
def _maps_route(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "destination")
    place = _place(world, a["destination"])
    distance = place["distance_km"] if place else 6.0
    speed = {"xe_may": 25, "o_to": 20, "di_bo": 4.5}.get(a.get("mode") or "xe_may", 25)
    minutes = max(3, round(distance / speed * 60))
    name = place["name"] if place else a["destination"]
    return f"Đến {name}: {distance} km, khoảng {minutes} phút", {
        "destination": name,
        "distance_km": distance,
        "minutes": minutes,
    }


@handles("maps.save_place")
def _maps_save(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    place = _find(world.data["places"], "id", a.get("place_id"), "địa điểm")
    place["saved_as"] = a.get("label") or place["name"]
    return f"Đã lưu {place['name']}", place


@handles("ride_hailing.get_quotes")
def _ride_quotes(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    _required(a, "destination")
    place = _place(world, a["destination"])
    distance = place["distance_km"] if place else 6.0
    name = place["name"] if place else a["destination"]
    quotes = [
        {
            "quote_id": world.next_id("q"),
            "vehicle": "xe máy",
            "price": int(12_000 + distance * 4_500) // 1000 * 1000,
            "pickup_minutes": 3,
        },
        {
            "quote_id": world.next_id("q"),
            "vehicle": "ô tô 4 chỗ",
            "price": int(25_000 + distance * 11_000) // 1000 * 1000,
            "pickup_minutes": 6,
        },
    ]
    world.data["quotes"] = {q["quote_id"]: {**q, "destination": name} for q in quotes}
    return (
        f"Báo giá đến {name}: xe máy {vnd(quotes[0]['price'])}, ô tô {vnd(quotes[1]['price'])}",
        quotes,
    )


@handles("ride_hailing.book")
def _ride_book(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    quote = world.data.get("quotes", {}).get(a.get("quote_id"))
    if quote is None:
        raise WorkflowInputError(
            "Báo giá không hợp lệ; hãy gọi ride_hailing.get_quotes trước."
        )
    ride = {
        "ride_id": world.next_id("ride"),
        "status": "đang đến đón",
        **quote,
        "driver": "Trần Văn Hùng",
        "plate": "59X1-234.56",
    }
    world.data["ride"] = ride
    return (
        f"Đã đặt {quote['vehicle']} đến {quote['destination']}, tài xế đến sau {quote['pickup_minutes']} phút",
        ride,
    )


@handles("ride_hailing.get_ride")
def _ride_get(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    ride = world.data.get("ride")
    return (
        ("Chưa có chuyến nào", None)
        if not ride
        else (f"Chuyến {ride['ride_id']}: {ride['status']}", ride)
    )


@handles("ride_hailing.cancel")
def _ride_cancel(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    ride = world.data.get("ride")
    if not ride or ride["ride_id"] != a.get("ride_id") or ride["status"] == "đã huỷ":
        raise WorkflowInputError("Không có chuyến đang hoạt động với mã này.")
    ride["status"] = "đã huỷ"
    return f"Đã huỷ chuyến {ride['ride_id']}", ride


@handles("food_delivery.list_restaurants")
def _restaurants(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    query = str(a.get("query") or "")
    rows = [
        {
            k: r[k]
            for k in ("id", "merchant_id", "name", "cuisine", "rating", "eta_minutes")
        }
        for r in world.data["restaurants"]
        if _matches(query, r["name"], r["cuisine"])
    ]
    return f"{len(rows)} quán: " + ", ".join(r["name"] for r in rows[:4]), rows


@handles("food_delivery.get_menu")
def _menu(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    restaurant = _find(world.data["restaurants"], "id", a.get("restaurant_id"), "quán")
    return (
        f"Thực đơn {restaurant['name']}: {len(restaurant['menu'])} món",
        restaurant["menu"],
    )


@handles("food_delivery.order_history")
def _orders(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    rows = world.data.get("orders", [])
    return f"{len(rows)} đơn gần đây", rows


@handles("food_delivery.place_order")
def _order(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    restaurant = _find(world.data["restaurants"], "id", a.get("restaurant_id"), "quán")
    items = a.get("items") or []
    if not isinstance(items, list) or not items:
        raise WorkflowInputError("Cần chọn ít nhất một món.")
    menu = {m["item_id"]: m for m in restaurant["menu"]}
    lines, total = [], 0
    for item in items:
        dish = menu.get(item.get("item_id")) if isinstance(item, dict) else None
        if dish is None:
            raise WorkflowInputError(
                "Món không có trong thực đơn; hãy xem lại food_delivery.get_menu."
            )
        quantity = max(1, int(item.get("quantity") or 1))
        lines.append(
            {"name": dish["name"], "quantity": quantity, "price": dish["price"]}
        )
        total += dish["price"] * quantity
    total += restaurant.get("delivery_fee", 15_000)
    payment = a.get("payment") or "cash"
    if payment == "ewallet":
        _debit_wallet(world, total, "food", restaurant["name"])
    order = {
        "order_id": world.next_id("order"),
        "restaurant": restaurant["name"],
        "items": lines,
        "total": total,
        "payment": payment,
        "status": "đang chờ quán nhận",
        "eta_minutes": restaurant["eta_minutes"],
    }
    world.data.setdefault("orders", []).append(order)
    return (
        f"Đã đặt đơn {restaurant['name']}, tổng {vnd(total)}, giao khoảng {restaurant['eta_minutes']} phút",
        order,
    )


@handles("food_delivery.cancel_order")
def _order_cancel(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    order = _find(world.data.get("orders", []), "order_id", a.get("order_id"), "đơn")
    if order["status"] != "đang chờ quán nhận":
        raise WorkflowInputError("Đơn đã được quán nhận, không huỷ được.")
    order["status"] = "đã huỷ"
    return f"Đã huỷ đơn {order['order_id']}", order


# --- information, media, home, library -------------------------------------------------


def _weather_city(world: MockWorld, location: object) -> tuple[str, dict[str, Any]]:
    cities = world.data["weather"]
    wanted = fold(location or world.data["user"]["city"])
    for city, report in cities.items():
        if fold(city) in wanted or wanted in fold(city):
            return city, report
    raise WorkflowInputError(
        "Chưa có dữ liệu thời tiết cho địa điểm này. Có: " + ", ".join(cities)
    )


@handles("weather.get_current")
def _weather_now(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    city, report = _weather_city(world, a.get("location"))
    now = report["current"]
    return f"{city}: {now['temperature_c']}°C, {now['condition']}", {
        "city": city,
        **now,
    }


@handles("weather.get_forecast")
def _weather_forecast(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    city, report = _weather_city(world, a.get("location"))
    days = report["forecast"][: int(a.get("days") or 3)]
    return f"Dự báo {city} {len(days)} ngày", {"city": city, "days": days}


@handles("music.list_tracks")
def _tracks(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    music = world.data["music"]
    query = str(a.get("query") or "")
    tracks = [t for t in music["tracks"] if _matches(query, t["title"], t["artist"])]
    return f"{len(tracks)} bài, {len(music['playlists'])} playlist", {
        "tracks": tracks,
        "playlists": music["playlists"],
    }


@handles("music.play")
def _play(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    music = world.data["music"]
    if a.get("track_id"):
        item = _find(music["tracks"], "id", a["track_id"], "bài hát")
        label = f"{item['title']} – {item['artist']}"
    elif a.get("playlist_id"):
        item = _find(music["playlists"], "id", a["playlist_id"], "playlist")
        label = f"playlist {item['name']}"
    else:
        raise WorkflowInputError(
            "Cần track_id hoặc playlist_id (xem music.list_tracks)."
        )
    music["now_playing"], music["paused"] = label, False
    return f"Đang phát {label}", {"now_playing": label}


@handles("music.control")
def _music_control(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    music = world.data["music"]
    action = a.get("action")
    if action in ("volume_up", "volume_down"):
        music["volume"] = max(
            0, min(100, music["volume"] + (10 if action == "volume_up" else -10))
        )
    elif action in ("pause", "resume"):
        music["paused"] = action == "pause"
    elif action not in ("next", "previous"):
        raise WorkflowInputError("Thao tác không hợp lệ.")
    return f"Nhạc: {action}, âm lượng {music['volume']}", {
        "action": action,
        "volume": music["volume"],
    }


@handles("music.add_to_playlist")
def _playlist_add(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    music = world.data["music"]
    track = _find(music["tracks"], "id", a.get("track_id"), "bài hát")
    playlist = _find(music["playlists"], "id", a.get("playlist_id"), "playlist")
    if track["id"] not in playlist["track_ids"]:
        playlist["track_ids"].append(track["id"])
    return f"Đã thêm {track['title']} vào {playlist['name']}", playlist


@handles("tv.guide")
def _tv_guide(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    tv = world.data["tv"]
    return f"{len(tv['channels'])} kênh", {
        "on": tv["on"],
        "channel": tv["channel"],
        "channels": tv["channels"],
    }


@handles("tv.tune")
def _tv_tune(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    tv = world.data["tv"]
    wanted = fold(a.get("channel")).replace(" ", "")
    for channel in tv["channels"]:
        if fold(channel["name"]).replace(" ", "") == wanted:
            tv["on"], tv["channel"] = True, channel["name"]
            return f"Đã chuyển sang {channel['name']}", {
                "channel": channel["name"],
                "now": channel["now"],
            }
    raise WorkflowInputError(
        "Kênh không có trong tv.guide. Có: "
        + ", ".join(c["name"] for c in tv["channels"])
    )


@handles("tv.control")
def _tv_control(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    tv = world.data["tv"]
    action = a.get("action")
    if action in ("on", "off"):
        tv["on"] = action == "on"
    elif action in ("volume_up", "volume_down"):
        tv["volume"] = max(
            0, min(100, tv["volume"] + (5 if action == "volume_up" else -5))
        )
    elif action == "mute":
        tv["volume"] = 0
    else:
        raise WorkflowInputError("Thao tác không hợp lệ.")
    return f"TV: {action}", {"on": tv["on"], "volume": tv["volume"]}


@handles("tv.record")
def _tv_record(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    tv = world.data["tv"]
    for channel in tv["channels"]:
        if fold(channel["name"]) == fold(a.get("channel")):
            for show in channel["schedule"]:
                if _matches(str(a.get("program") or ""), show["program"]):
                    recording = {"channel": channel["name"], **show}
                    tv.setdefault("recordings", []).append(recording)
                    return (
                        f"Đã hẹn ghi {show['program']} lúc {show['time']} trên {channel['name']}",
                        recording,
                    )
            raise WorkflowInputError("Không thấy chương trình này trong lịch kênh.")
    raise WorkflowInputError("Kênh không có trong tv.guide.")


@handles("smart_home.get_status")
def _home_status(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    home = world.data["smart_home"]
    devices = [
        d
        for d in home["devices"]
        if (not a.get("room") or _matches(str(a["room"]), d["room"]))
        and (not a.get("device_type") or d["type"] == a["device_type"])
    ]
    payload: dict[str, object] = {"devices": devices}
    if not a.get("room") and not a.get("device_type"):
        payload["scenes"] = home["scenes"]
    return f"{len(devices)} thiết bị", payload


def _device(
    world: MockWorld, device_id: object, kind: str | None = None
) -> dict[str, Any]:
    device = _find(world.data["smart_home"]["devices"], "id", device_id, "thiết bị")
    if kind and device["type"] != kind:
        raise WorkflowInputError(f"Thiết bị {device['name']} không phải loại {kind}.")
    return device


def _set_fields(device: dict[str, Any], a: Mapping[str, Any], *fields: str) -> None:
    for field in fields:
        if a.get(field) is not None:
            device[field] = a[field]


@handles("smart_home.light_set")
def _light(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    device = _device(world, a.get("device_id"), "light")
    _set_fields(device, a, "on", "brightness")
    return f"{device['name']}: {'bật' if device['on'] else 'tắt'}", device


@handles("smart_home.fan_set")
def _fan(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    device = _device(world, a.get("device_id"), "fan")
    _set_fields(device, a, "on", "speed")
    return f"{device['name']}: {'bật' if device['on'] else 'tắt'}", device


@handles("smart_home.climate_set")
def _climate(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    device = _device(world, a.get("device_id"), "climate")
    if a.get("mode") or a.get("temperature"):
        device["on"] = True
    _set_fields(device, a, "on", "mode", "temperature")
    return (
        f"{device['name']}: {device.get('temperature')}°C {device.get('mode')}",
        device,
    )


@handles("smart_home.switch_set")
def _switch(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    device = _device(world, a.get("device_id"), "switch")
    device["on"] = bool(a.get("on"))
    return f"{device['name']}: {'bật' if device['on'] else 'tắt'}", device


@handles("smart_home.scene_run")
def _scene(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    home = world.data["smart_home"]
    scene = _find(home["scenes"], "id", a.get("scene_id"), "ngữ cảnh")
    for action in scene["actions"]:
        _device(world, action["device_id"]).update(action["set"])
    return f"Đã chạy ngữ cảnh '{scene['name']}'", scene


@handles("library.search")
def _books(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    query = str(a.get("query") or "")
    rows = [b for b in world.data["books"] if _matches(query, b["title"], b["author"])]
    return f"{len(rows)} cuốn sách", rows


@handles("library.reserve")
def _book_reserve(world: MockWorld, a: Mapping[str, Any]) -> tuple[str, object]:
    book = _find(world.data["books"], "id", a.get("book_id"), "sách")
    if book["available"]:
        book["available"] = False
        result = {"book": book["title"], "status": "giữ tại quầy 3 ngày"}
    else:
        book["queue"] = book.get("queue", 0) + 1
        result = {
            "book": book["title"],
            "status": f"xếp hàng chờ, vị trí {book['queue']}",
        }
    return f"Đã đặt giữ '{book['title']}': {result['status']}", result


def missing_handlers() -> list[str]:
    """Catalog tools without a backend (tests keep this empty)."""
    return sorted(set(TOOLS) - set(_HANDLERS))


def parse_now(value: str) -> datetime:
    return datetime.fromisoformat(value)
