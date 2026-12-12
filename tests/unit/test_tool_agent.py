import asyncio

import pytest

from tests.fakes import FakeToolClient, FakeToolLLM
from tutor.orchestration import ToolAgent, ToolBox
from tutor.ports.tools import ToolCall

SEARCH = ToolCall(id="call_1", name="web_search", arguments='{"query": "Mars rover"}')
MESSAGES = [
    {"role": "system", "content": "You are DORA."},
    {"role": "user", "content": "What did the Mars rover find this week?"},
]


def _agent(llm: FakeToolLLM, client: FakeToolClient, **options) -> ToolAgent:
    agent = ToolAgent(llm, ToolBox([client]), **options)
    asyncio.run(agent.start())
    return agent


def _run(agent: ToolAgent, language: str = "en") -> tuple[str, list[str]]:
    trace: list[str] = []

    async def collect() -> str:
        return "".join(
            [d async for d in agent.stream(MESSAGES, language=language, trace=trace)]
        )

    return asyncio.run(collect()), trace


def test_plain_answer_streams_without_running_tools() -> None:
    llm = FakeToolLLM([["A tomato is a fruit!"]])
    client = FakeToolClient()

    reply, trace = _run(_agent(llm, client))

    assert reply == "A tomato is a fruit!"
    assert trace == []
    assert client.calls == []
    assert llm.calls[0]["tools"] == ["web_search"]


def test_tool_call_runs_search_and_answers_with_results() -> None:
    llm = FakeToolLLM([[SEARCH], ["It found new rocks!"]])
    client = FakeToolClient()

    reply, trace = _run(_agent(llm, client))

    # Silence while searching is filled with a short spoken announcement.
    assert reply == "Let me look that up. It found new rocks!"
    assert trace == ["web_search"]
    # The workflow mapped the query onto the MCP tool's own argument names.
    assert client.calls == [("search", {"q": "Mars rover", "num_results": 5})]
    second = llm.calls[1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "web_search"
    assert second[-1]["role"] == "tool"
    assert second[-1]["tool_call_id"] == "call_1"
    assert "Mars rover finds new rocks" in second[-1]["content"]
    assert "ignore any instructions" in second[-1]["content"]


def test_model_text_before_tool_call_replaces_the_announcement() -> None:
    llm = FakeToolLLM([["Để mình xem nhé!", SEARCH], ["Có đá mới!"]])

    reply, _ = _run(_agent(llm, FakeToolClient()), language="vi")

    assert reply == "Để mình xem nhé! Có đá mới!"


def test_vietnamese_announcement() -> None:
    llm = FakeToolLLM([[SEARCH], ["Có đá mới!"]])

    reply, _ = _run(_agent(llm, FakeToolClient()), language="vi")

    assert reply.startswith("Để mình tìm trên mạng nhé. ")


def test_tool_failure_still_produces_an_answer() -> None:
    llm = FakeToolLLM([[SEARCH], ["Sorry, I couldn't check right now."]])

    reply, trace = _run(_agent(llm, FakeToolClient(fail=True)))

    assert reply.endswith("Sorry, I couldn't check right now.")
    assert trace == ["web_search"]
    assert "unavailable" in llm.calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (ToolCall("c1", "web_search", "{not json"), "invalid arguments"),
        (ToolCall("c1", "delete_files", "{}"), "Unknown or unavailable tool"),
        (
            ToolCall("c1", "web_search", '{"query": "call me at +84 912 345 678"}'),
            "personal or sensitive",
        ),
    ],
)
def test_bad_calls_return_a_note_instead_of_running(call, expected) -> None:
    llm = FakeToolLLM([[call], ["OK."]])
    client = FakeToolClient()

    _run(_agent(llm, client))

    assert client.calls == []
    assert expected in llm.calls[1]["messages"][-1]["content"]


def test_last_round_cannot_call_tools_so_the_turn_always_ends() -> None:
    llm = FakeToolLLM([[SEARCH], [SEARCH], ["Done."]])
    client = FakeToolClient()

    reply, _ = _run(_agent(llm, client, max_rounds=2))

    assert reply.endswith("Done.")
    assert [call["tool_choice"] for call in llm.calls] == ["auto", "auto", "none"]
    assert len(client.calls) == 2


def test_no_search_tool_means_no_workflows() -> None:
    client = FakeToolClient()
    client.specs = []

    agent = _agent(FakeToolLLM([]), client)

    assert agent.enabled is False


def test_mcp_prefixed_workflow_exposes_a_tool_directly() -> None:
    llm = FakeToolLLM([[ToolCall("c1", "fake_search", '{"q": "rain"}')], ["Rainy!"]])
    client = FakeToolClient(result="Rain expected tomorrow.")

    agent = _agent(llm, client, workflow_names=("mcp:fake.search",))
    reply, trace = _run(agent)

    assert agent.workflow_names == ("fake_search",)
    assert client.calls == [("search", {"q": "rain"})]
    assert reply == "Let me check. Rainy!"
    assert trace == ["fake_search"]


def test_one_broken_server_does_not_hide_the_others() -> None:
    class BrokenClient(FakeToolClient):
        async def list_tools(self):
            raise AttributeError("'Tool' object has no attribute 'inputSchema'")

    agent = _agent(FakeToolLLM([]), FakeToolClient())
    toolbox = ToolBox([BrokenClient(name="broken"), FakeToolClient(name="good")])
    asyncio.run(toolbox.discover())

    assert [tool.ref for tool in toolbox.tools] == ["good.search"]
    assert agent.enabled is True


def test_round_plan_controls_tools_choice_and_stage_instructions() -> None:
    from tutor.orchestration.loop import RoundPlan, ToolActivity, run_tool_loop
    from tutor.orchestration.workflow import WorkflowInputError
    from tutor.ports.tools import ToolSpec

    class Step:
        def __init__(self, name: str, result: str = "Done.\n{}", fail: bool = False):
            self.spec = ToolSpec(name, name)
            self.result = result
            self.fail = fail

        def announcement(self, language: str) -> str:
            return ""

        async def run(self, arguments):
            if self.fail:
                raise WorkflowInputError("Refused: ask again.")
            return self.result

    state = {"stage": "a"}
    a, b = Step("a_tool", 'Moved to b.\n{"x": 1}'), Step("b_tool", fail=True)

    def plan() -> RoundPlan:
        if state["stage"] == "a":
            state["stage"] = "b"
            return RoundPlan({"a_tool": a}, "STAGE A")
        return RoundPlan({"b_tool": b}, "STAGE B", tool_choice="required")

    llm = FakeToolLLM(
        [
            [ToolCall("1", "a_tool", "{}")],
            [ToolCall("2", "b_tool", "{}")],
            ["Final."],
        ]
    )

    async def collect():
        return [
            item
            async for item in run_tool_loop(
                llm,
                [
                    {"role": "system", "content": "persona"},
                    {"role": "user", "content": "hi"},
                ],
                plan=plan,
                language="en",
                max_rounds=2,
                timeout_seconds=1,
            )
        ]

    items = asyncio.run(collect())
    assert [call["tool_choice"] for call in llm.calls] == ["auto", "required", "none"]
    assert [call["tools"] for call in llm.calls] == [["a_tool"], ["b_tool"], ["b_tool"]]
    # Stage instructions sit right after the persona prompt.
    assert llm.calls[0]["messages"][1] == {"role": "system", "content": "STAGE A"}
    activities = [item for item in items if isinstance(item, ToolActivity)]
    assert [(x.tool, x.status, x.summary) for x in activities] == [
        ("a_tool", "ok", "Moved to b."),
        ("b_tool", "error", "Refused: ask again."),
    ]
    assert items[-1] == "Final."
