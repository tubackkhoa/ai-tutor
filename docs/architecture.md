# AI Tutor Architecture

Status: implemented baseline, 2026-12-07

## Summary

The MVP now uses a modular monolith with clear API, application, port, adapter,
contract, runtime, and browser-module boundaries. `app.py` remains a small
compatibility entrypoint and the browser page is now a semantic HTML shell.

This is deliberately not a microservice redesign. One process keeps model
loading, local inference, WebSocket streaming, and deployment simple while
making the code independently testable and replaceable.

## Implemented Baseline

| Area | Implementation |
|------|----------------|
| Backend entrypoint | `app.py` exports `tutor.main.app`; the original routes remain unchanged |
| Application | `tutor/application/` owns sentence streaming and the turn pipeline |
| Providers | `tutor/ports/` defines capabilities; `tutor/adapters/` contains FFmpeg, Parakeet, Ollama, and Chatterbox |
| Contracts | Pydantic validates inbound turn configs; typed models preserve outbound wire messages |
| Runtime | `tutor/runtime/providers.py` owns model caches, provider construction, warmup, and shutdown |
| Frontend | `static/index.html` is markup only; CSS and ES modules own capture, VAD, WAV, playback, transport, state, and view behavior |
| Tests | Python unit/contract/integration tests and Node browser-module tests use fakes and never load MLX models |
| Remaining risk | Dependency versions are not locked and the real Apple Silicon smoke baseline still needs recording |

## Runtime Flow

```text
Browser microphone
  -> AudioWorklet/ScriptProcessor capture
  -> continuous VAD + pre-roll + end-of-speech detection
  -> 16 kHz mono PCM16 WAV
  -> POST-equivalent WebSocket config + binary frame
  -> audio preprocessor (fast path or FFmpeg)
  -> Parakeet STT
  -> transcript event
  -> Ollama streaming deltas
       -> text_delta events to browser immediately
       -> sentence splitter
       -> serialized Chatterbox sentence generation
       -> PCM16 binary frames
  -> browser Web Audio scheduling
  -> text_done + tts_done
```

Stop-audio and barge-in invalidate the current turn, close its socket, cancel
upstream LLM work, stop queued TTS, and stop scheduled browser buffers.

## Folder Structure

The current layout follows these boundaries. Add modules only when a real
responsibility needs a home.

```text
.
├── app.py                         # compatibility entrypoint: app:app
├── tutor/
│   ├── main.py                    # create_app + single composition root
│   ├── config.py                  # typed settings loaded once
│   ├── lifecycle.py               # model/runtime resource lifecycle
│   ├── api/
│   │   ├── http.py                # / and /api/health
│   │   └── ws_turn.py             # WebSocket framing and protocol translation
│   ├── application/
│   │   ├── turn_service.py        # STT -> LLM -> TTS orchestration
│   │   ├── events.py              # provider-neutral turn events
│   │   └── text_stream.py         # sentence splitting and cancellation
│   ├── contracts/
│   │   ├── http.py                # health/home response contracts
│   │   └── ws_turn.py             # validated inbound/outbound wire messages
│   ├── domain/
│   │   ├── messages.py            # roles, bounded conversation history
│   │   ├── prompts.py             # tutor prompt policy
│   │   └── speech_text.py         # TTS-safe text normalization
│   ├── ports/
│   │   ├── audio.py               # AudioPreprocessor
│   │   ├── stt.py                 # SpeechToText
│   │   ├── llm.py                 # StreamingChatModel
│   │   └── tts.py                 # StreamingTextToSpeech
│   ├── adapters/
│   │   ├── audio/ffmpeg.py
│   │   ├── stt/parakeet_mlx.py
│   │   ├── llm/ollama.py
│   │   └── tts/chatterbox_mlx.py
│   └── runtime/
│       └── providers.py           # model caches, locks, adapter construction
├── static/
│   ├── index.html                 # semantic shell only
│   ├── css/app.css
│   └── js/
│       ├── main.js                # browser composition root
│       ├── state/store.js
│       ├── audio/capture.js
│       ├── audio/vad.js
│       ├── audio/wav.js
│       ├── audio/playback.js
│       ├── transport/turn_socket.js
│       ├── conversation/history.js
│       └── ui/dom.js
├── tests/
│   ├── unit/
│   ├── contract/
│   ├── integration/
│   └── browser/
├── docs/
├── package.json                   # ES-module test runner only
├── requirements-dev.txt
└── voice/reference.wav
```

`app.py` remains a compatibility shim so `uvicorn app:app` continues to work.
The top-level `tutor` package avoids a module and package both being named
`app`.

## Module Responsibilities

| Module | Owns | Must not own |
|--------|------|--------------|
| `api/http.py` | HTTP routes and response mapping | Prompt policy or provider calls |
| `api/ws_turn.py` | Accept/close, frame order, contract validation, event serialization | STT/LLM/TTS implementation details |
| `application/turn_service.py` | Turn lifecycle, concurrency, cancellation, ordered events | FastAPI or MLX SDK types |
| `domain/` | Prompt rules, bounded messages, speech text rules | Network calls or browser state |
| `ports/` | Stable provider-neutral capabilities | Concrete SDK imports |
| `adapters/` | Parakeet, Ollama, Chatterbox, FFmpeg integration | API framing or browser behavior |
| `runtime/` | Model caches, locks, construction, shutdown | Business decisions |
| `contracts/ws_turn.py` | Wire schema and protocol versioning | Provider-specific fields |
| Browser `transport/` | WebSocket lifecycle and protocol adaptation | VAD math or DOM rendering |
| Browser `audio/` | Capture, VAD, WAV encoding, playback scheduling | Conversation policy |
| Browser `state/` + `ui/` | Explicit state and rendering | Model/provider behavior |

## Dependency Rules

```text
api -> application -> ports
 |         |           ^
 v         v           |
contracts domain      adapters
              ^          ^
              |          |
          runtime/composition
```

- Dependencies point inward toward application/domain ports.
- Adapters implement ports and may import provider SDKs.
- The composition root is the only place that selects concrete adapters.
- Browser modules use standard ES module imports with no build step initially.
- Cross-layer data uses dataclasses, Pydantic models, or primitives, never
  Parakeet, Ollama, Chatterbox, NumPy model objects, or WebSocket objects.

## Provider Interfaces

The exact names can change during implementation, but the capabilities should
remain this narrow:

```python
class AudioPreprocessor(Protocol):
    def prepare(self, data: bytes, suffix: str, workdir: Path) -> Path: ...

class SpeechToText(Protocol):
    def transcribe(self, wav_path: Path) -> str: ...

class StreamingChatModel(Protocol):
    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]: ...

class StreamingTextToSpeech(Protocol):
    sample_rate: int
    def stream_pcm16(self, text: str) -> Iterator[bytes]: ...
```

`TurnService` moves blocking provider calls to worker threads, serializes TTS
where required by MLX, and emits a provider-neutral event stream. The
WebSocket API translates those events into the existing wire format.

## Shared Contracts And Configuration

- Validate inbound config, roles, history bounds, suffix, and message types at
  the WebSocket boundary.
- Centralize event discriminators and payload models in one backend contract
  module; document the same event table for browser transport tests.
- Preserve the current unversioned `/ws/turn` during migration. Add capability
  or version negotiation only through a separate approved change.
- Load environment values once into a frozen typed settings object.
- Resolve filesystem paths from the project root, not import-time globals.
- Keep the tutor system prompt in `domain/prompts.py`; clients may override it
  only through the existing validated field.

## Extension Paths

New LLM provider: implement `StreamingChatModel`, select it in the composition
root, and reuse the turn service and browser protocol.

New STT or TTS provider: implement the corresponding port and preserve sample
rate/format metadata on emitted audio.

New voice model: keep model loading and conditioning in a TTS adapter/runtime
cache; UI and turn orchestration remain unchanged.

New learning capability: add an application service and ports under a feature
namespace only after its behavior and storage contract are known. Do not build
a generic plugin platform preemptively.

## Architectural Decisions

| Accepted Decision | Rationale |
|-------------------|-----------|
| Keep one backend process | All AI models are local and latency-sensitive; service boundaries would add coordination cost |
| Use ports/adapters | Allows deterministic tests and provider replacement without changing turn or UI logic |
| Keep vanilla browser ES modules | Current UI needs no framework; modules improve testability without a build/runtime migration |
| Preserve wire format during refactor | Avoids simultaneous frontend/backend risk and protects streaming behavior |
| Introduce composition root and typed config | Makes model caches, locks, and providers explicit and replaceable |
| Add contract tests before route extraction | Prevents subtle event-order, cancellation, and PCM regressions |

These decisions are now represented in code and covered by the baseline test
suite.

## Non-Goals

- No microservices, message broker, database, authentication, or cloud
  dependency in this architecture phase.
- No framework or TypeScript migration without a separate measured decision.
- No change to VAD thresholds, TTS chunking, playback scheduling, or wire
  payloads as part of a structural-only refactor.
- No full-duplex model redesign until the current turn architecture is covered
  by regression tests and an approved feature design.
