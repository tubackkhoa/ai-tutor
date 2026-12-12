from __future__ import annotations

import asyncio
import json

import pytest

from tests.fakes import FakeToolLLM
from tutor.orchestration.apps.catalog import APPS, TOOLS
from tutor.orchestration.apps.scenarios import load_scenarios
from tutor.orchestration.apps.world import missing_handlers
from tutor.orchestration.profiles import DEFAULT_AGENT_ID, build_profiles
from tutor.orchestration.runtime import AgentActivity, AgentRuntime
from tutor.orchestration.tickets import TicketStore
from tutor.orchestration.workflow import WorkflowInputError
from tutor.ports.tools import ToolCall

# --- catalog, data, and app rules -------------------------------------------------


def test_every_catalog_tool_has_a_backend_and_valid_schema() -> None:
    assert missing_handlers() == []
    for tool in TOOLS.values():
        assert tool.kind in ("read", "write")
        assert tool.parameters["type"] == "object"
        required = set(tool.parameters.get("required", ()))
        assert required <= set(tool.parameters["properties"]), tool.name
        assert "." not in tool.function_name


def test_scenarios_load_with_known_apps_and_timezone() -> None:
    scenarios = load_scenarios()
    assert set(scenarios) == {
        "telecom-4g-fault",
        "telecom-topup",
        "telecom-internet",
        "telecom-contact",
        "telecom-subscription",
    }
    assert [s.id for s in scenarios.values() if s.is_default] == ["telecom-4g-fault"]
    for scenario in scenarios.values():
        assert scenario.current_time.utcoffset() is not None
        assert all(app in APPS for app in scenario.apps)
        assert scenario.suggestions


@pytest.mark.parametrize("scenario_id", sorted(load_scenarios()))
def test_every_argument_free_read_tool_runs_in_every_scenario(scenario_id: str) -> None:
    scenario = load_scenarios()[scenario_id]
    world = scenario.new_world()
    world.state["verified"] = True
    for name in scenario.tool_names:
        tool = TOOLS[name]
        if tool.kind == "read" and not tool.parameters.get("required"):
            summary, _, data = world.call(name, {}).partition("\n")
            assert summary
            json.loads(data)


def test_worlds_are_independent_copies() -> None:
    scenario = load_scenarios()["telecom-topup"]
    first, second = scenario.new_world(), scenario.new_world()
    first.call("ewallet.topup_mobile", {"phone": "0903456712", "amount": 50_000})
    assert first.data["ewallet"]["balance"] == 4_950_000
    assert second.data["ewallet"]["balance"] == 5_000_000
    assert scenario.data["ewallet"]["balance"] == 5_000_000


def test_hotline_verification_rules() -> None:
    world = load_scenarios()["telecom-4g-fault"].new_world()
    with pytest.raises(WorkflowInputError, match="Cần xác thực"):
        world.call("tra_cuu.data_usage", {})
    with pytest.raises(WorkflowInputError, match="3 chữ số"):
        world.call("tra_cuu.verify_identity", {"id_last4": "278"})
    assert world.state["verify_attempts"] == 0  # a short read is not an attempt
    assert "đọc lại" in world.call("tra_cuu.verify_identity", {"id_last4": "1234"})
    assert "lần thứ hai" in world.call("tra_cuu.verify_identity", {"id_last4": "1215"})
    with pytest.raises(WorkflowInputError, match="chuyển điện thoại viên"):
        world.call("tra_cuu.verify_identity", {"id_last4": "4567"})
    assert world.state["verified"] is False


def test_payments_enforce_balance_and_phone_format() -> None:
    world = load_scenarios()["telecom-internet"].new_world()
    with pytest.raises(WorkflowInputError, match="không đủ"):
        world.call("bill_payment.pay", {"bill_id": "bill_net_11", "source": "ewallet"})
    assert world.data["ewallet"]["balance"] == 180_000
    world.call("bill_payment.pay", {"bill_id": "bill_net_11", "source": "bank"})
    assert world.data["bank"]["accounts"][0]["balance"] == 12_450_000 - 245_000
    with pytest.raises(WorkflowInputError, match="đã được thanh toán"):
        world.call("bill_payment.pay", {"bill_id": "bill_net_11", "source": "bank"})
    for phone in ("09012349996", "123", "0901-234-99"):
        with pytest.raises(WorkflowInputError, match="10 chữ số"):
            world.call("ewallet.topup_mobile", {"phone": phone, "amount": 10_000})
    with pytest.raises(WorkflowInputError, match="Số tiền"):
        world.call("ewallet.topup_mobile", {"phone": "0987654321", "amount": -5})


def test_contact_search_ignores_case_and_diacritics() -> None:
    world = load_scenarios()["telecom-topup"].new_world()
    assert "Bác Ba" in world.call("contacts.search", {"query": "bac ba"})
    assert "Cô Mai" in world.call("contacts.search", {"query": "CÔ MAI"})
    assert world.call("contacts.search", {"query": "Anh Nam"}).startswith("Không có")


# --- profiles and the hotline stage graph ------------------------------------------


def test_profiles_put_dora_first_and_keep_tools_inside_the_scenario() -> None:
    profiles = build_profiles()
    assert next(iter(profiles)) == DEFAULT_AGENT_ID
    assert profiles[DEFAULT_AGENT_ID].scenario is None
    for profile in profiles.values():
        if profile.scenario is None:
            continue
        assert profile.language == "vi"
        allowed = set(profile.scenario.tool_names)
        for stage in profile.graph.stages:
            assert set(stage.tools) <= allowed, (profile.id, stage.name)


@pytest.mark.parametrize(
    ("state", "stage", "tools"),
    [
        ({}, "intake", {"tiep_nhan.classify"}),
        ({"classified": True}, "verify", {"tra_cuu.verify_identity"}),
        (
            {"classified": True, "verify_attempts": 2},
            "must_transfer",
            {"tiep_nhan.transfer_to_agent"},
        ),
        (
            {"classified": True, "verified": True, "verified_turn": 3, "turn": 3},
            "verified",
            set(),
        ),
        (
            {"classified": True, "verified": True, "verified_turn": 3, "turn": 4},
            "assist",
            {"tra_cuu.data_usage"},
        ),
        ({"classified": True, "call_closed": True}, "closed", set()),
    ],
)
def test_hotline_router(state: dict[str, object], stage: str, tools: set[str]) -> None:
    profile = build_profiles()["telecom-4g-fault"]
    plan = profile.plan(state)
    assert plan.stage.name == stage
    assert tools <= set(plan.stage.tools)
    if stage in ("intake", "verify", "verified", "must_transfer"):
        assert "tra_cuu.data_usage" not in plan.stage.tools
    if stage == "must_transfer":
        assert plan.stage.tool_choice == "required"
        assert plan.stage.tools == ("tiep_nhan.transfer_to_agent",)
    if stage == "closed":
        assert plan.stage.tools == ()


# --- runtime with a scripted model ---------------------------------------------------


def _call(name: str, arguments: dict[str, object], index: int = 0) -> ToolCall:
    return ToolCall(f"c{index}", name.replace(".", "__"), json.dumps(arguments))


async def _turn(runtime, agent, conversation, text, history, *, fresh=False):
    items = [
        item
        async for item in runtime.stream(
            agent, conversation, text, history, fresh=fresh
        )
    ]
    reply = "".join(item for item in items if isinstance(item, str))
    steps = [item for item in items if isinstance(item, AgentActivity)]
    return reply, steps


def test_hotline_two_failed_verifications_force_a_transfer() -> None:
    llm = FakeToolLLM(
        [
            [
                _call(
                    "tiep_nhan.classify",
                    {
                        "nhom": "Báo hỏng DV di động",
                        "the_loai": "Mobile Internet 4G",
                        "loai": "Lỗi không truy cập được",
                    },
                )
            ],
            ["Dạ, anh đang gọi từ số đuôi 567, phải không ạ?"],
            [_call("tra_cuu.verify_identity", {"id_last4": "1234"})],
            ["Dạ, chưa khớp ạ."],
            [_call("tra_cuu.verify_identity", {"id_last4": "1215"})],
            [
                _call(
                    "tiep_nhan.transfer_to_agent",
                    {"ly_do": "Xác thực giấy tờ không khớp 2 lần"},
                )
            ],
            ["Dạ, em xin chuyển máy cho điện thoại viên ạ."],
        ]
    )
    tickets = TicketStore()
    runtime = AgentRuntime(llm, build_profiles(), tickets)

    async def scenario() -> None:
        greeting = runtime.greet("telecom-4g-fault", "call-1")
        history = [{"role": "assistant", "content": greeting}]
        reply, steps = await _turn(
            runtime, "telecom-4g-fault", "call-1", "máy anh không vào được 4G", history
        )
        assert [s.tool for s in steps] == ["tiep_nhan.classify"]
        assert steps[0].stage == "intake"
        assert reply.startswith("Dạ, anh chờ em kiểm tra")  # spoken while the tool runs
        assert runtime.stage("telecom-4g-fault", "call-1") == "verify"

        _, steps = await _turn(
            runtime, "telecom-4g-fault", "call-1", "một hai ba bốn", history
        )
        assert steps[0].status == "ok"
        _, steps = await _turn(
            runtime, "telecom-4g-fault", "call-1", "một hai một năm", history
        )
        assert [s.tool for s in steps] == [
            "tra_cuu.verify_identity",
            "tiep_nhan.transfer_to_agent",
        ]
        assert [s.stage for s in steps] == ["verify", "must_transfer"]

    asyncio.run(scenario())
    # The forced-transfer round required a tool call; the closed stage forbids them.
    choices = [call["tool_choice"] for call in llm.calls]
    assert choices[5] == "required" and llm.calls[5]["tools"] == [
        "tiep_nhan__transfer_to_agent"
    ]
    assert choices[6] == "none"
    # Spoken digits reach the model as digits.
    assert llm.calls[4]["messages"][-1]["content"] == "1215"
    [ticket] = tickets.list()
    assert ticket.status == "escalated"
    assert ticket.template_id == "telecom_4g_fault"
    assert ticket.channel == "hotline_198"
    assert ticket.turns[0].reply.startswith("Viettel xin chào")
    assert ticket.validation_errors == []


def test_hotline_rejects_account_tools_before_verification() -> None:
    llm = FakeToolLLM(
        [
            [
                _call(
                    "tiep_nhan.classify",
                    {
                        "nhom": "Báo hỏng DV di động",
                        "the_loai": "Mobile Internet 4G",
                        "loai": "Lỗi",
                    },
                )
            ],
            [_call("tra_cuu.data_usage", {})],
            ["Dạ, anh cho em xin 4 số cuối giấy tờ ạ."],
        ]
    )
    runtime = AgentRuntime(llm, build_profiles(), TicketStore())

    async def scenario():
        return await _turn(runtime, "telecom-4g-fault", "c", "mất 4G", [], fresh=True)

    _, steps = asyncio.run(scenario())
    assert [(s.tool, s.status) for s in steps] == [
        ("tiep_nhan.classify", "ok"),
        ("tra_cuu.data_usage", "error"),
    ]
    assert "tra_cuu__data_usage" not in llm.calls[1]["tools"]


def test_assistant_request_runs_tools_in_order_and_files_one_ticket() -> None:
    llm = FakeToolLLM(
        [
            [
                "Để mình kiểm tra nhé. ",
                _call("contacts.search", {"query": "bác Ba"}),
                _call("bill_payment.list_bills", {}, 1),
            ],
            [
                _call("ewallet.topup_mobile", {"phone": "0903456712", "amount": 50000}),
                _call(
                    "ewallet.transfer", {"contact_id": "ct_mai", "amount": 486000}, 1
                ),
            ],
            ["Xong rồi bạn."],
        ]
    )
    tickets = TicketStore()
    runtime = AgentRuntime(llm, build_profiles(), tickets)

    async def scenario():
        return await _turn(
            runtime, "telecom-topup", "a", "nạp cho bác Ba", [], fresh=True
        )

    reply, steps = asyncio.run(scenario())
    assert reply == "Để mình kiểm tra nhé. Xong rồi bạn."
    assert all(step.status == "ok" for step in steps)
    assert llm.calls[0]["tool_choice"] == "auto"
    assert len(llm.calls[0]["tools"]) == len(
        load_scenarios()["telecom-topup"].tool_names
    )
    [ticket] = tickets.list()
    assert ticket.channel == "voice"
    assert ticket.status == "resolved"
    assert ticket.template_id == "payment_topup"
    assert ticket.fields["payment_type"] == "nạp tiền điện thoại"
    assert ticket.fields["amount"] == 50000


def test_confirmation_continues_the_waiting_ticket() -> None:
    llm = FakeToolLLM(
        [
            [_call("contacts.search", {"query": "cô Mai"})],
            ["Bạn muốn chuyển 486.000 đồng cho cô Mai phải không?"],
            [_call("ewallet.transfer", {"contact_id": "ct_mai", "amount": 486000})],
            ["Xong rồi, đã chuyển 486.000 đồng."],
            [_call("ewallet.get_balance", {})],
            ["Ví còn 4.514.000 đồng."],
        ]
    )
    tickets = TicketStore()
    runtime = AgentRuntime(llm, build_profiles(), tickets)
    asked = [
        {"role": "user", "content": "chuyển tiền điện cho cô Mai"},
        {
            "role": "assistant",
            "content": "Bạn muốn chuyển 486.000 đồng cho cô Mai phải không?",
        },
    ]

    async def scenario():
        await _turn(
            runtime, "telecom-topup", "a", "chuyển tiền điện cho cô Mai", [], fresh=True
        )
        [waiting] = tickets.list()
        assert waiting.status == "waiting_customer"
        await _turn(runtime, "telecom-topup", "a", "đúng rồi", asked)
        await _turn(runtime, "telecom-topup", "a", "ví còn bao nhiêu", asked)

    asyncio.run(scenario())
    newest, transfer = tickets.list()
    assert transfer.status == "resolved"
    assert [turn.request for turn in transfer.turns] == [
        "chuyển tiền điện cho cô Mai",
        "đúng rồi",
    ]
    assert transfer.fields["amount"] == 486000
    # Once resolved, the next request files its own ticket.
    assert [turn.request for turn in newest.turns] == ["ví còn bao nhiêu"]


def test_assistant_turn_without_tools_files_no_ticket_and_fresh_resets_data() -> None:
    llm = FakeToolLLM(
        [
            [_call("ewallet.topup_mobile", {"phone": "0903456712", "amount": 50000})],
            ["Đã nạp."],
            ["Chào bạn."],
            [_call("ewallet.get_balance", {})],
            ["Còn 5.000.000 đồng."],
        ]
    )
    tickets = TicketStore()
    runtime = AgentRuntime(llm, build_profiles(), tickets)

    async def scenario():
        await _turn(runtime, "telecom-topup", "a", "nạp", [], fresh=True)
        await _turn(
            runtime,
            "telecom-topup",
            "a",
            "chào",
            [
                {"role": "user", "content": "nạp"},
                {"role": "assistant", "content": "Đã nạp."},
            ],
        )
        return await _turn(runtime, "telecom-topup", "a", "số dư?", [], fresh=True)

    _, steps = asyncio.run(scenario())
    assert len(tickets.list()) == 2
    assert (
        steps[0].summary == "Số dư ví 5.000.000 đ"
    )  # a new conversation starts from the scenario data


def test_cancelled_turn_still_records_the_tools_that_ran() -> None:
    llm = FakeToolLLM(
        [
            [_call("subscriptions.cancel", {"subscription_id": "sub_zing"})],
            ["Đã huỷ gói Zing. ", "Mình nhắn Tí luôn nhé."],
        ]
    )
    tickets = TicketStore()
    runtime = AgentRuntime(llm, build_profiles(), tickets)

    async def scenario() -> None:
        stream = runtime.stream("telecom-subscription", "s", "huỷ zing", [], fresh=True)
        async for item in stream:
            if isinstance(item, str) and "Zing" in item:
                break  # barge-in
        await stream.aclose()

    asyncio.run(scenario())
    [ticket] = tickets.list()
    assert ticket.tool_calls[0].name == "subscriptions.cancel"
    assert ticket.fields["action"] == "huỷ"


def test_unknown_agent_is_rejected() -> None:
    runtime = AgentRuntime(FakeToolLLM([]), build_profiles(), TicketStore())
    with pytest.raises(ValueError, match="Unknown agent"):
        runtime.profile("nope")
    with pytest.raises(ValueError, match="not a scenario agent"):
        runtime.greet(DEFAULT_AGENT_ID, "x")
