from tutor.orchestration.tickets import (
    TicketStore,
    TicketTurn,
    ToolRecord,
    fill_assistant_ticket,
    fill_hotline_ticket,
)


def _store() -> TicketStore:
    return TicketStore(max_tickets=2, clock=lambda: "2026-12-05T08:30:00Z")


def test_resolved_hotline_ticket_fills_template_fields() -> None:
    store = _store()
    ticket = store.open(
        conversation_id="c",
        agent_id="telecom-4g-fault",
        channel="hotline_198",
        customer_id="0981234567",
    )
    ticket.turns.append(
        TicketTurn(
            "máy anh mất 4G",
            "Dạ...",
            "ok",
            [
                ToolRecord(
                    "tra_cuu.verify_identity",
                    {"id_last4": "4567"},
                    "ok",
                    "Khớp thông tin chủ thuê bao",
                ),
                ToolRecord(
                    "tra_cuu.data_usage", {}, "ok", "Gói SD70: hôm nay dùng 1.0GB/1.0GB"
                ),
            ],
        )
    )
    state = {
        "classification": {
            "nhom": "Báo hỏng DV di động",
            "the_loai": "Mobile Internet 4G",
            "loai": "Lỗi không truy cập được",
        },
        "current_package": "SD70",
        "closure": "resolved",
        "closure_cause": "Hết data ngày",
        "closure_outcome": "Khách đã được hướng dẫn",
    }
    fill_hotline_ticket(ticket, state)
    assert ticket.id.startswith("TK-20261205-")
    assert ticket.template_id == "telecom_4g_fault"
    assert ticket.status == "resolved"
    assert ticket.fields["goi_dang_dung"] == "SD70"
    assert ticket.fields["kiem_tra_da_lam"].startswith("1. Xác thực")
    assert "2. " in ticket.fields["kiem_tra_da_lam"]
    assert ticket.validation_errors == []
    assert ticket.description == "máy anh mất 4G"

    fill_hotline_ticket(ticket, {**state, "closure_cause": ""})
    assert ticket.validation_errors == ["Thiếu trường bắt buộc: nguyen_nhan"]


def test_store_keeps_the_newest_tickets() -> None:
    store = _store()
    ids = [
        store.open(
            conversation_id=str(i), agent_id="a", channel="voice", customer_id="x"
        ).id
        for i in range(3)
    ]
    assert [t.id for t in store.list()] == [ids[2], ids[1]]
    assert store.get(ids[0]) is None


def test_failed_assistant_request_waits_for_the_customer() -> None:
    store = _store()
    ticket = store.open(
        conversation_id="c", agent_id="a", channel="voice", customer_id="x"
    )
    turn = TicketTurn(
        "nạp 500 triệu",
        "Ví không đủ tiền.",
        "error",
        [
            ToolRecord(
                "ewallet.topup_mobile",
                {"phone": "0961234501", "amount": 500000000},
                "error",
                "Ví điện tử không đủ tiền",
            )
        ],
    )
    ticket.turns.append(turn)
    fill_assistant_ticket(ticket)
    assert ticket.status == "waiting_customer"
    assert ticket.to_dict()["status_label"] == "Chờ khách bổ sung"
    assert ticket.fields["payment_type"] == "nạp tiền điện thoại"
    assert ticket.outcome == ""


def test_refused_step_waits_even_after_successful_lookups() -> None:
    store = _store()
    ticket = store.open(
        conversation_id="c", agent_id="a", channel="voice", customer_id="x"
    )
    turn = TicketTurn(
        "sửa số chị Lan",
        "Số anh đọc có 11 chữ số, anh đọc lại giúp mình nhé.",
        "ok",
        [
            ToolRecord("contacts.search", {"query": "Lan"}, "ok", "1 liên hệ: Chị Lan"),
            ToolRecord(
                "contacts.update",
                {"contact_id": "ct_lan", "phone": "09012349996"},
                "error",
                "Số điện thoại không hợp lệ",
            ),
        ],
    )
    ticket.turns.append(turn)
    fill_assistant_ticket(ticket)
    assert ticket.status == "waiting_customer"


def test_lookup_template_prefers_the_app_with_a_specific_template() -> None:
    store = _store()
    ticket = store.open(
        conversation_id="c", agent_id="a", channel="voice", customer_id="x"
    )
    turn = TicketTurn(
        "nạp cho bác Ba",
        "Bạn muốn nạp bao nhiêu? Ví còn 5.000.000 đồng.",
        "ok",
        [
            ToolRecord("contacts.search", {"query": "Ba"}, "ok", "1 liên hệ: Bác Ba"),
            ToolRecord("ewallet.get_balance", {}, "ok", "Số dư ví 5.000.000 đ"),
        ],
    )
    ticket.turns.append(turn)
    fill_assistant_ticket(ticket)
    assert ticket.template_id == "payment_topup"
    # Nothing done yet and the reply asks the user: the request waits.
    assert ticket.status == "waiting_customer"

    ticket.turns.append(
        TicketTurn(
            "50 nghìn",
            "Xong rồi, đã nạp 50.000 đồng cho bác Ba.",
            "ok",
            [
                ToolRecord(
                    "ewallet.topup_mobile",
                    {"phone": "0903456712", "amount": 50000},
                    "ok",
                    "Đã nạp 50.000 đ cho 0903456712",
                )
            ],
        )
    )
    fill_assistant_ticket(ticket)
    assert ticket.status == "resolved"
    assert ticket.description == "nạp cho bác Ba"
    assert ticket.fields["amount"] == 50000
    assert ticket.outcome == "Đã nạp 50.000 đ cho 0903456712"


def test_answered_lookup_is_resolved() -> None:
    store = _store()
    ticket = store.open(
        conversation_id="c", agent_id="a", channel="voice", customer_id="x"
    )
    ticket.turns.append(
        TicketTurn(
            "ví còn bao nhiêu",
            "Ví điện tử của bạn còn 5.000.000 đồng.",
            "ok",
            [ToolRecord("ewallet.get_balance", {}, "ok", "Số dư ví 5.000.000 đ")],
        )
    )
    fill_assistant_ticket(ticket)
    assert ticket.status == "resolved"
