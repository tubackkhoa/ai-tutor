# Voice-Agent Workflows (Selectable Agents)

DORA, the general companion, stays the default voice agent. The **VOICE AGENT**
selector in the conversation panel switches to a scenario agent: a different
persona with its own workflow, tools, and simulated app data. All scenario data
is fake and is labelled "DỮ LIỆU MÔ PHỎNG" in the UI; no real account, payment,
or message is ever touched.

| Agent id | Mode | What it does |
|----------|------|--------------|
| `dora` (default) | companion | Unchanged DORA path: memory, camera, MCP web search |
| `telecom-4g-fault` | hotline | 198 call centre: classify → confirm number → verify ID → diagnose 4G → advise add-on → close or transfer |
| `telecom-topup` | assistant | Mobile top-up, wallet transfers, bills |
| `telecom-internet` | assistant | Pay a bill from the wallet, fall back to the bank, notify by SMS |
| `telecom-contact` | assistant | Edit contacts, chat apps, calendar, recent calls |
| `telecom-subscription` | assistant | Find and cancel subscriptions by renewal date, notify someone |

## Turn flow

```text
browser (agent_id) ──/ws/turn──► TurnService
                                   │ agent_id == "dora" → existing DORA path
                                   ▼
                         AgentRuntime.stream()
                           session = SessionStore[agent_id, conversation_id]
                           state["turn"] += 1
                           ┌──────────── run_tool_loop ────────────┐
                           │ each round: profile.plan(state)        │
                           │   → stage (StageGraph route)           │
                           │   → tools allowed in that stage        │
                           │   → stage instructions, tool_choice    │
                           │ model → tool calls → MockWorld rules   │
                           └────────────────────────────────────────┘
                           finally: ticket recorded (also on barge-in)
```

- The stage is routed **before every model round**, so a verification that
  succeeds mid-turn unlocks the account tools in the next round of the same turn.
- Tool calls run in the order the model chose (`concurrent=False`): payments
  and transfers must not race.
- The last round always runs with `tool_choice="none"`, so every turn ends
  with spoken text.
- `agent_step` events (tool, status, one-line summary, stage) go to the
  workflow panel. They are never spoken and never enter the history.
- `text_done.agent_stage` gives the stage that will apply to the next turn,
  for the panel's "BƯỚC" label.

## Why not LangGraph

LangGraph was measured on this project's Python 3.12 venv:

| Cost | LangGraph + langchain-core |
|------|----------------------------|
| Extra packages | 39 |
| Disk | ~63 MB |
| Resident RAM after import | +~60 MB |
| Import time (M-series laptop) | ~2.5 s, several times that on a Cortex-A53 |

The target device has 2 GB of RAM. The graphs needed here are small: the
largest has six nodes and one conditional router. They need three things:

| LangGraph concept | Here |
|-------------------|------|
| Nodes | `Stage(name, instructions, tools, tool_choice)` in `orchestration/graph.py` |
| Conditional edges | `route(state) -> stage name`, a pure function, evaluated before each model round |
| Checkpointer | `SessionStore` (in memory, LRU, 1 h TTL, 200 sessions) holding the `MockWorld` |
| Tool node | the shared `run_tool_loop` in `orchestration/loop.py` (also used by DORA's MCP agent) |

If a future workflow needs durable checkpoints, human-in-the-loop interrupts
across processes, or parallel branches with joins, revisit LangGraph then.
`StageGraph` is deliberately shaped like it (named nodes plus a router), so
porting would be mechanical.

## The hotline graph

```text
            ┌────────┐ classified  ┌────────┐ verified_turn == turn ┌──────────┐
   start ──►│ intake ├────────────►│ verify ├──────────────────────►│ verified │ (one turn:
            └────────┘             └───┬────┘                       └────┬─────┘  ask a check question)
                                       │ attempts ≥ 2                     │ next turn
                                       ▼                                  ▼
                               ┌───────────────┐                    ┌────────┐
                               │ must_transfer │ tool_choice=        │ assist │ diagnose, advise,
                               │               │ "required"          └───┬────┘ end_call
                               └───────┬───────┘                         │
                                       └──────────► closed ◄─────────────┘
                                         (transfer_to_agent / end_call)
```

The rules the business cares about are enforced **in code**, not only in the
prompt:

- `tra_cuu.verify_identity` accepts exactly 4 digits. Fewer or more digits are
  not counted as an attempt. A third try after two failures is refused.
- Account lookups (`subscriber_status`, `data_usage`, …) raise
  `WorkflowInputError` until the caller is verified. The model gets the
  Vietnamese reason and tells the customer.
- After two failures the stage forces `transfer_to_agent` with
  `tool_choice="required"`; DeepSeek honours it.
- Package questions (`list_packages`, `package_info`) need no verification.
- `list_packages` only returns packages open for registration (SD70 is closed).

## Assistant agents

An assistant agent has a single stage that holds every tool of the scenario's
apps (`single_stage`). The persona prompt gives the rules:

- look data up before acting;
- follow the user's conditions ("nếu… thì…");
- ask before guessing;
- never "fix" a number the user read out.

The app backends still enforce the hard limits:

- the balance must cover a payment;
- a phone number must be 10 digits starting with 0;
- a bill cannot be paid twice;
- IDs must exist.

Before the model sees the user's text, a run of four or more spoken digit
words becomes digits (`spoken_digits_to_numbers`). "không chín không một, hai
ba bốn, chín chín chín sáu" therefore reaches the model as `09012349996`.
Those are 11 digits, so the tool rejects the number and the bot asks again.
It does not silently drop a digit.

## Files

| File | Role |
|------|------|
| `orchestration/loop.py` | `run_tool_loop`, `RoundPlan(workflows, instructions, tool_choice)`, `ToolActivity` |
| `orchestration/graph.py` | `Stage`, `StageGraph`, `single_stage` |
| `orchestration/session.py` | `SessionStore[T]`: per-conversation state with TTL and LRU bounds |
| `orchestration/profiles.py` | `AgentProfile`, personas, stage texts, hotline router, `build_profiles()` |
| `orchestration/runtime.py` | `AgentRuntime`: greet, stream a turn, report the stage, record tickets |
| `orchestration/tickets.py` | `Ticket`, `TicketStore`, template filling for hotline and assistant tickets |
| `orchestration/apps/catalog.py` | 25 apps / 92 tools with JSON schemas (`app.tool` ↔ `app__tool`) |
| `orchestration/apps/world.py` | `MockWorld`: simulated app backends and their rules |
| `orchestration/apps/scenarios.py` | Loads `data/scenarios/*.json` + `data/assistant_common.json` |
| `domain/vi_speech.py` | Vietnamese TTS normalizer and spoken-digit parser |
| `api/agents.py` | `GET /api/agents`, `GET/DELETE /api/tickets`, `GET /api/tickets/{id}` |
| `static/js/agents/client.js`, `state/agent_state.js`, `ui/agent_panel.js` | Selector, suggestions, workflow panel, tickets |

## Tickets

Tickets are kept in memory only (at most 200) and are lost when the server
restarts. They are simulated records for the demo.

- **Hotline:** one ticket per call. Every turn is appended. The template fields
  (`nhom`, `the_loai`, `loai`, `goi_dang_dung`, `nguyen_nhan`,
  `kiem_tra_da_lam`) are filled from the call state. Status:
  - `open` while the call runs;
  - `resolved` after `end_call`;
  - `escalated` after `transfer_to_agent`.
- **Assistant:** one ticket per request that used tools. The template is
  chosen by the app that was written to, or else the most specific app that
  was read: `payment_topup`, `finance`, `telecom_service_registration`,
  `planning` or `general`. Status:
  - `resolved` once an action succeeded, or for a lookup that was answered;
  - `waiting_customer` when a step was refused, or when nothing was done yet
    and the reply asks the user something (for example a confirmation before
    moving money). The user's next turn continues the same ticket, so "đúng
    rồi" completes it.

## Vietnamese speech normalizer

Scenario agents speak only Vietnamese. Before TTS, `normalize_vietnamese_speech`
rewrites the text so Piper reads it correctly. The forms below were checked by
round-tripping Piper output through the Vietnamese Sherpa STT.

| Written | Spoken |
|---------|--------|
| `10.000 đồng`, `4.950.000 đ` | mười nghìn đồng, bốn triệu chín trăm năm mươi nghìn đồng |
| `0903456712`, `1800 8098` | digit by digit (phone numbers grouped 4-3-3) |
| `*101#` | sao một không một thăng |
| `14:20`, `06/12` | mười bốn giờ hai mươi phút, ngày sáu tháng mười hai |
| `2GB`, `500MB` | hai gi ga bai, năm trăm mê ga bai |
| `ST10K`, `SD70` | ét tê mười ca, ét đê bảy mươi |
| `data` | đa ta |

`SentenceTTSSplitter` does not split inside numbers like `4.950.000`, and it
normalizes the text before stripping symbols. DORA's English/Vietnamese path
is unchanged: the normalizer runs only for agents whose language is `vi`.
Vietnamese-only agents skip language ID and transcribe as Vietnamese directly
(`LanguageHintedSpeechToText.transcribe_as`).

## Adding a scenario agent

1. **Data only, for a new assistant.** Add
   `orchestration/apps/data/scenarios/<id>.json` with:
   - `id`, `mode: "assistant"`, `title`, `summary`, `category_label`,
     `customer_id`;
   - `user`, `current_time`, `timezone`;
   - `apps`, the app ids from `catalog.APPS`;
   - `suggestions`;
   - `data`, which overrides `assistant_common.json`.

   It appears in the selector after a restart.
2. **A new app or tool.** Declare it in `catalog.py`: the schema, plus `kind`
   (`read` or `write`). Implement the handler in `MockWorld`. The test
   `test_every_catalog_tool_has_a_backend_and_valid_schema` fails until
   both exist.
3. **A new staged workflow,** like the hotline:
   - write the stage texts and a `route(state)` function in `profiles.py`;
   - keep the business rules in `MockWorld`, not only in the prompt;
   - add router cases to `test_hotline_router`, or a sibling test.

Never put real personal data, credentials, or real account numbers in
scenario files.

## Checks

- Unit tests:
  - `tests/unit/test_scenario_agents.py`: catalog, rules, router, runtime,
    tickets in the runtime;
  - `test_tickets.py`;
  - `test_vi_speech.py`;
  - `test_tool_agent.py`: the shared loop and `tool_choice`.
- `tests/integration/test_agents_api.py`: the agents API, greeting order,
  the WebSocket agent turn and `agent_stage`.
- `tests/browser/agent_state.test.js` and `turn_socket.test.js`.
- A live evaluation against DeepSeek covered:
  - the hotline happy path;
  - two failed verifications, ending in a forced transfer;
  - a request for a human;
  - package questions without verification;
  - top-up plus transfer;
  - a top-up larger than the balance;
  - a wallet-to-bank fallback followed by an SMS;
  - an 11-digit phone number;
  - calendar and recent calls;
  - a subscription cancelled by its renewal date.

  First audio arrived in 0.3–1.5 s after each turn.
