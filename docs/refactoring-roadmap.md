# Incremental Refactoring Roadmap

> History of the web version, kept for its reasons. Paths are from before the split into
> `robot/` and `mobile/` (2026-12-26); see `architecture.md` for today's layout.

Status: Pipecat bilingual runtime complete, 2026-12-11

The user approved the modularization and companion expansion. The voice tutor,
camera/vision orchestration, long-term memory, text/image input, and privacy
controls are implemented. Remaining work is hardware verification and hardening.

## Priority 0: Baseline And Guardrails — Complete Except Hardware Baseline

Goal: make current behavior observable before moving code.

- Record the baseline behavior of `/`, `/api/health`, and `/ws/turn`.
- Extract and unit-test TTS text cleaning and `SentenceTTSSplitter` behavior.
- Add fake-provider WebSocket contract tests for the current event sequence.
- Add generated 16 kHz WAV fixtures and test the no-decode fast path.
- Add browser-level tests for WAV encoding, VAD state transitions, cancellation,
  and scheduled PCM playback.
- Pin the known-working dependency set in a lock file after verifying Ubuntu
  ARM64 compatibility.
- Define first-token, first-audio, barge-in-stop, and memory baselines on the
  reference Mac.

Completed:

- Added Python unit, adapter-contract, and WebSocket integration tests.
- Added Node tests for WAV encoding, downsampling, VAD commit, and barge-in.
- Added static-shell serving tests.
- Corrected runtime documentation and provider configuration.

Remaining:

- Pin dependencies after validating the selected Ubuntu ARM64 environment.
- Record the real hardware latency and memory baseline.

Exit criteria:

- Tests load no speech model and make no DeepSeek request.
- Existing APIs and event ordering are asserted.
- A real Ubuntu ARM64 smoke test passes before any behavior-sensitive move.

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
- Wrap PyAV and selected speech/LLM providers in adapters.
- Move model caches, locks, and HTTP client ownership into runtime resources.
- Lazy-load model libraries inside adapters instead of at application import.
- Build concrete dependencies once in the composition root.

Exit criteria:

- Contract tests use deterministic fakes.
- Swapping Pipecat STT, TTS, or the DeepSeek HTTP adapter requires no application
  or API edits.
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
- Chromium desktop and kiosk audio unlock behavior remains intact.
- Browser tests exercise barge-in, pause/resume, visibility changes, and
  existing-context reuse.

## Priority 6: Hardening And Evolution — Partially Complete

Goal: improve robustness after boundaries are stable.

- Add audio duration and event-size limits beyond the current history/image caps.
- Add structured logs and latency metrics without recording private audio or
  full conversation content by default.
- Add a documented provider factory/capability mechanism if real provider
  expansion requires it.
- Add learning-domain modules only when a concrete feature is approved.
- Reassess Python dependency locking, CI, packaging, and release automation.

## Priority 7: Multimodal Companion And Memory — Complete

- Camera Off / Ready / Live modes with explicit consent and indicators.
- Server-driven visual intent and same-WebSocket frame resolution.
- Camera capture, image upload, multi-image context, client-only frame expiry.
- Text, voice, image, and combined audio + supplemental text turns.
- Local vision provider, live selected-frame observations, and no-fabrication errors.
- SQLite long-term memory with semantic retrieval, deduplication, expiry, privacy filtering, and CRUD.

## Priority 8: DeepSeek Providers — Superseded

- Added standalone text and vision adapters for bearer-authenticated Chat Completions.
- Parse standard SSE `chat.completion.chunk` content without exposing reasoning fields.
- Added OpenAI-compatible text/vision adapters.
- Later removed provider switching and all Ollama adapters.
- `deepseek-flash` is now the only accepted model for text and image calls.

## Priority 9: Hardware And Release Hardening — Next

- Verify real camera permission and Live Vision on Ubuntu Chromium and kiosk mode.
- Verify DeepSeek Flash text and vision requests with real credentials.
- Measure first visual response, live-frame latency, memory retrieval overhead, and peak memory.
- Benchmark Pipecat multilingual Whisper small and Base on the real Cortex-A53
  for English and Vietnamese, then choose the safe quality/memory default.
- Pin dependencies and add CI for Python/Node suites.

## Priority 10: Pipecat Bilingual Voice Migration — Complete

- Moved local Whisper and Piper execution behind Pipecat services.
- Replaced the English-only Base model with multilingual Whisper small.
- Added Whisper Tiny LID with lazy English Base and Vietnamese Sherpa
  Zipformer routing.
- Added deterministic English/Vietnamese response and voice routing.
- Cached English high and Vietnamese medium Piper voices and enforced one
  stream sample rate.
- Removed custom Whisper, OpenVINO, Piper, and Ollama adapters.
- Preserved `/ws/turn`, event ordering, PCM16 framing, vision, memory, and
  cancellation contracts.
- Verified real local English/Vietnamese STT and TTS on the reference machine.

## Explicitly Deferred

- Full rewrite of the UI.
- React/Vue/TypeScript migration.
- Separate audio/LLM/TTS services.
- New token-stream or WebSocket protocol versions without an adapter period.
- Server-side VAD replacement of the existing browser VAD.
- Cloud model fallback, accounts, or cloud learner persistence.

## Next Gate

Run the real Ubuntu ARM64 audio + camera + vision smoke test, compare Whisper
small vs Base memory, verify DeepSeek Flash with real credentials, and lock
dependencies. Apply duration/event limits separately so capability changes and
hardening remain independently reversible.
