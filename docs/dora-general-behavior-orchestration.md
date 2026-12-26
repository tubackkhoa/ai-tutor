# DORA General Behavior Orchestration

Status: first implementation slice complete, 2026-12-08

Source: `DORA General Behavior Orchestration (1).pdf`

## Decision

The [GBO] General Behavior Orchestration center is implemented as one
provider-neutral application service:

- `tutor/application/behavior_orchestrator.py` arbitrates the active behavior
  and capability set.
- `tutor/domain/behavior.py` owns the stable capability, mode, expression, and
  decision contracts.
- `TurnService` consumes one behavior plan per turn and remains responsible for
  streaming, cancellation, TTS, and WebSocket event ordering.

The orchestrator does not call model SDKs or browser APIs. It combines the
existing Perception, Language, Memory, Safety, Expression, Session, and
Extension capabilities without moving their implementations out of their
established modules.

## Arbitration Order

The current deterministic priority is:

1. [SAF] Safety and privacy constraints.
2. [PER] Perception when an image or current-scene grounding is required.
3. [MEM] Explicit memory-retrieval or memory-storage control.
4. [EXT] Learning and extension intent.
5. [LIN] General language and knowledge response.

[SES] Session continuity and [SYN] capability synergy are applied across the
chosen behavior. Safety remains active as a background filter even when it is
not the primary behavior.

## Dialogue Flow

What DORA does with a turn is chosen by `orchestration/dialogue_flow.py`, a
LangGraph graph of rules. It asks no model, and the same turn always gives the same
plan (the early reply depends on that).

```text
START -> perceive -> understand -> arbitrate -+-> one step ----------+-> coordinate -> END
                                              +-> comfort beside it -+
```

- `perceive`: settled before the words: safety, nothing heard, DORA speaking first.
- `understand`: intent, feeling and clear cases (`domain/situation.py`).
- `arbitrate`: exactly one behaviour (answer, ask again, open up, observe, silent)
  with its reason and what lost. Exclusions first, then the cases in `_cases` order.
- The step adds only its own lines (`domain/dialogue_steps.py`). The core prompt
  (`domain/prompts.py`) holds only what every turn needs.
- `coordinate`: whether to ask back, offers, the name, a break, reading a transcript.

What has to last between turns is times and counts in `application/talk_state.py`,
kept apart for the owner and for others: a refused offer rests 5 minutes, nothing
playful is offered for 10 minutes after a worrying disclosure, a break is suggested
after 20 minutes, a story has at most four parts. "Dừng", "thôi", "im đi" end the turn
as `empty_transcript` with `nothing_to_say`.

`turn_info` carries `behavior`, `reason`, `rejected`, `intent` and `steps` as codes,
never words. To add a case: a pattern in `situation.py`, a step with its lines, one
line in `_cases`, and a sentence in `tests/unit/test_dialogue_flow.py`.

## Graph-To-Code Mapping

| Graph node | Current implementation | Status |
|------------|------------------------|--------|
| [GBO] General Behavior Orchestration | `BehaviorOrchestrator.plan()` returns one `TurnBehavior` | Implemented |
| [ARB] Arbitration | Capabilities: `BehaviorOrchestrator`; what to do with the turn: `DialogueFlow` (LangGraph) | Implemented |
| [SES] Session | Conversation ID plus bounded client history; closes after a goodbye, 5 idle minutes, or 60 s with nobody in Live Vision | Implemented |
| [SYN] Synergizing | Active-capability plan and multi-capability synergy flag | Implemented |
| [SAF] Safety filters | LangGraph child-safety flow (`orchestration/safety_flow.py`): bilingual rules, optional classifier, fixed support/redirect replies, category guidance | Implemented |
| [PER] Perception | Existing visual-intent planner plus image/live-context routing | Implemented for camera/image |
| [AUD] Audio perception | Browser microphone, VAD, and STT pipeline | Implemented baseline |
| [CAM] Camera perception | Consent-bound Camera Ready, capture, upload, and Live Vision | Implemented |
| [DIA] Diagnostics | Image/audio context reaches the multimodal model | Implemented for model-based diagnosis |
| [DEC] Action decision | Behavior plan chooses visual, memory, learning, or conversational action | Implemented baseline |
| [LIN] Language and knowledge | Existing prompts, history, provider streaming, and English/Vietnamese dominant-language routing | Implemented bilingual |
| [MEM] Memory, identity, continuity | SQLite memory, retrieval, deduplication, privacy controls, DORA identity prompt | Implemented |
| [EMO] Expressive presence | Spoken TTS plus screen expression state in `text_done` | Implemented for screen/voice |
| [SCR] Screen expression | `behavior_mode` and `screen_expression` drive the UI behavior badge | Implemented baseline |
| [EXT] Skills and experiences | Learning intent activates extension guidance; no external account actions are claimed | Implemented policy hook |

## Explicit Non-Goals In This Slice

The graph also includes robot lights, physical touch, vibration, movement,
sound effects, and external learning-platform execution. Those require device
or partner adapters and are not simulated.

The current extension hook may suggest age-appropriate learning experiences,
but it must never claim that DORA opened or completed an ElsaSpeak, Duolingo,
or other external activity unless a real adapter reports success.

## Turn Contract

`text_done` now includes additive orchestration metadata:

```json
{
  "behavior_mode": "perception",
  "screen_expression": "warm",
  "active_capabilities": [
    "safety",
    "session",
    "perception",
    "language",
    "memory",
    "expression"
  ]
}
```

These fields contain no image data, credentials, or private memory text. The
UI uses them only for a compact behavior-state indicator.

## Memory And Safety Rules

- An explicit “do not remember” or “forget this” request disables retrieval and
  storage for that turn.
- Safety turns disable retrieval and storage and add cautious response guidance.
- The child-safety flow's assessment is an input to arbitration: support,
  redirect, and serious categories select Safety mode; gentler categories
  (sad, bullied, risky, private details, rude words) keep the chosen behavior
  with safety guidance, no memory storage, and no tools.
- Support and redirect turns answer with a fixed reply and never call the
  language model, memory, camera, or tools.
- Sensitive credentials are never stored and must not be repeated.
- Relevant memories are used only when the behavior plan allows retrieval.
- Camera and microphone consent behavior is unchanged.
- DORA starts a conversation herself only in Live Vision, only for the enrolled
  owner, and only about visible laughter or sadness (`SPEAK_FIRST`).
- When the voice is not the owner's, retrieval and storage are disabled for the
  turn. When other people are around, memories come up only if the owner asks.

## Future Adapter Boundaries

- Physical expression: add an `ExpressionProvider` port for lights, sound,
  vibration, movement, and touch feedback.
- Extension execution: add an `ExtensionProvider` port with explicit
  user-confirmed actions and provider-reported success.
- Richer diagnostics: add perception ports without exposing model SDK objects
  to application code.
- Family policy: add a policy provider that narrows, but never bypasses, the
  built-in safety baseline.

## Verification

- Safety overrides ordinary response behavior.
- Visual questions select Perception and still request a frame when required.
- Memory-control language disables retrieval and storage.
- English-learning requests activate Extension synergy.
- Vietnamese turns select Vietnamese response guidance and voice output.
- Mixed turns mirror the dominant detected language without unnecessary translation.
- WebSocket event order and binary PCM framing remain unchanged.
