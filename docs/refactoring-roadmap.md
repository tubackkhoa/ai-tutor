# Incremental Refactoring Roadmap

Status: baseline implementation complete, 2026-12-07

The user approved the modularization. Priorities 0 through 5 are implemented in
the current worktree; remaining verification and hardening work is listed
below. Future behavior changes should continue to use small, reversible slices.

## Priority 0: Baseline And Guardrails — Complete Except Hardware Baseline

Goal: make current behavior observable before moving code.

- Record the baseline behavior of `/`, `/api/health`, and `/ws/turn`.
- Extract and unit-test TTS text cleaning and `SentenceTTSSplitter` behavior.
- Add fake-provider WebSocket contract tests for the current event sequence.
- Add generated 16 kHz WAV fixtures and test the no-FFmpeg fast path.
- Add browser-level tests for WAV encoding, VAD state transitions, cancellation,
  and scheduled PCM playback.
- Pin the known-working dependency set in a lock file after verifying Apple
  Silicon compatibility.
- Define first-token, first-audio, barge-in-stop, and memory baselines on the
  reference Mac.

Completed:

- Added Python unit, adapter-contract, and WebSocket integration tests.
- Added Node tests for WAV encoding, downsampling, VAD commit, and barge-in.
- Added static-shell serving tests.
- Corrected runtime documentation and example Ollama model configuration.

Remaining:

- Pin dependencies after validating the selected Apple Silicon environment.
- Record the real hardware latency and memory baseline.

Exit criteria:

- Tests load no MLX model and need no running Ollama instance.
- Existing APIs and event ordering are asserted.
- A real Apple Silicon smoke test passes before any behavior-sensitive move.

## Priority 1: Low-Risk Pure Logic Extraction — Complete

Goal: reduce `app.py` without changing runtime behavior.

- Move settings into `tutor/config.py`.
- Move the system prompt into `tutor/domain/prompts.py`.
- Move TTS cleaning and sentence splitting into `tutor/domain/speech_text.py`
  and `tutor/application/text_stream.py`.
- Move bounded history/message validation into `tutor/domain/messages.py`.
- Temporarily import these modules back into `app.py` to preserve `app:app`.

Exit criteria:

- No endpoint or wire payload changes.
- Pure modules have unit tests.
- Heavy model imports are not required to test these modules.

## Priority 2: Ports, Adapters, And Composition — Complete

Goal: make providers replaceable and adapters independently testable.

- Add `AudioPreprocessor`, `SpeechToText`, `StreamingChatModel`, and TTS ports.
- Wrap FFmpeg, Parakeet, Ollama, and Chatterbox in adapters.
- Move model caches, locks, and HTTP client ownership into runtime resources.
- Lazy-load model libraries inside adapters instead of at application import.
- Build concrete dependencies once in the composition root.

Exit criteria:

- Contract tests use deterministic fakes.
- Swapping Ollama, STT, or TTS requires no application or API edits.
- The existing health payload and startup behavior are preserved.

## Priority 3: Turn Application Service — Complete

Goal: isolate the stateful STT -> streaming LLM -> sentence TTS pipeline.

- Introduce provider-neutral turn events and a `TurnService`.
- Move concurrency, cancellation, queue shutdown, and reply assembly into the
  service.
- Keep WebSocket send serialization in the API adapter.
- Preserve transcript-first behavior and sentence-level TTS startup.

Exit criteria:

- The same client sees the same event order and PCM framing.
- Disconnect, stop-audio, and barge-in terminate all work and queues.
- Integration tests cover STT failure, LLM failure, TTS failure, empty input,
  and mid-stream disconnect.
- Latency is not materially worse than the recorded baseline.

## Priority 4: HTTP And WebSocket Adapters — Complete

Goal: leave `app.py` as a compatibility shim and make the API boundary explicit.

- Move `/` and `/api/health` to `tutor/api/http.py`.
- Move `/ws/turn` frame handling and event serialization to
  `tutor/api/ws_turn.py`.
- Add Pydantic request/response and turn event contracts.
- Replace deprecated FastAPI startup/shutdown callbacks with lifespan where
  behavior remains identical.
- Change `app.py` to export `app` from the new composition root.

Exit criteria:

- `uvicorn app:app` remains the canonical command.
- `/ws/turn` accepts the current client without modification.
- Invalid frames fail with an explicit protocol error instead of backend state
  corruption.

## Priority 5: Browser Module Extraction — Complete

Goal: make VAD, transport, playback, state, and rendering independently
testable.

- Move CSS to `static/css/app.css`.
- Move pure WAV and VAD calculations into testable ES modules.
- Extract microphone capture and AudioWorklet fallback.
- Extract TTS playback scheduling.
- Extract `/ws/turn` transport and turn state.
- Keep a small `main.js` composition root and existing DOM IDs during the move.

Exit criteria:

- No visible UI or interaction change.
- Desktop Chrome and iOS Safari audio unlock behavior remains intact.
- Browser tests exercise barge-in, pause/resume, visibility changes, and
  existing-context reuse.

## Priority 6: Hardening And Evolution — Next

Goal: improve robustness after boundaries are stable.

- Add audio-size, duration, event-size, and history bounds.
- Add structured logs and latency metrics without recording private audio or
  full conversation content by default.
- Add a documented provider factory/capability mechanism if real provider
  expansion requires it.
- Add learning-domain modules only when a concrete feature is approved.
- Reassess Python dependency locking, CI, packaging, and release automation.

## Explicitly Deferred

- Full rewrite of the UI.
- React/Vue/TypeScript migration.
- Separate audio/LLM/TTS services.
- New token-stream or WebSocket protocol versions without an adapter period.
- Server-side VAD replacement of the existing browser VAD.
- Cloud model fallback, accounts, databases, or learner persistence.

## Next Gate

Run the real Apple Silicon smoke test, record first-token/first-audio latency,
then lock dependencies. Apply protocol/audio size limits as a separate reviewed
change so structural refactoring and behavior hardening remain independently
reversible.
