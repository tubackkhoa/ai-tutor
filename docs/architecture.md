# AI Tutor Architecture

Status: Ubuntu ARM64 edge runtime implemented, 2026-12-09

## Summary

The companion uses a modular monolith with clear API, application, port,
adapter, contract, runtime, and browser-module boundaries. `app.py` remains a
small compatibility entrypoint and the browser page is a semantic HTML shell.

This is deliberately not a microservice redesign. One process keeps model
loading, local inference, WebSocket streaming, and deployment simple while
making the code independently testable and replaceable.

## Implemented Baseline

| Area | Implementation |
|------|----------------|
| Backend entrypoint | `app.py` exports `tutor.main.app`; the original routes remain unchanged |
| Behavior | `tutor/application/behavior_orchestrator.py` arbitrates DORA safety, perception, language, memory, expression, session, and extension capabilities |
| Application | `tutor/application/` owns conversation, multimodal-input, vision, memory, and streaming turn orchestration |
| Providers | `tutor/ports/` defines capabilities; adapters include PyAV, Sherpa-ONNX Moonshine (default), faster-whisper, OpenVINO, Ollama/OpenAI-compatible text/vision, SQLite memory, Piper, and Sherpa Pocket cloned TTS |
| Contracts | Pydantic validates inbound turn configs; typed models preserve outbound wire messages |
| Runtime | `tutor/runtime/providers.py` owns model caches, provider construction, warmup, and shutdown |
| Frontend | Markup, CSS, and ES modules own audio, camera consent/modes, frame selection, visual cache, memory UI, transport, state, and rendering |
| Tests | Python unit/contract/integration tests and Node browser tests use fake providers/camera and never load STT or TTS models |
| Memory | Browser-session short-term history; local SQLite long-term memories only |
| Privacy | Camera/mic require explicit actions; frames are client-session-only and never persisted by default |
| Remaining risk | Dependency versions are not locked and the real Ubuntu ARM64 smoke baseline still needs recording |

## Runtime Flow

```text
Browser text / microphone / uploaded image / Camera Ready / Live Vision
  -> short-term browser conversation history
  -> /ws/turn validated config (+ optional binary audio)
  -> Sherpa-ONNX Moonshine Tiny INT8 STT for local edge voice turns
  -> General Behavior Orchestrator arbitrates safety and capabilities
  -> MultimodalInputOrchestrator classifies required perception
       -> reuse fresh client visual context
       -> or vision_request -> local capture/upload -> vision_response
  -> ConversationOrchestrator retrieves relevant long-term memories
  -> configured text provider (Ollama or OpenAI-compatible), or configured
     vision provider with original question + image(s)
  -> text_delta events immediately
       -> sentence splitter
       -> serialized Piper or Sherpa Pocket sentence generation
       -> PCM16 binary frames
  -> browser Web Audio scheduling
  -> text_done + tts_done

Live Vision (explicit mode)
  -> local frame interval + pixel-change selection
  -> /api/vision/observe
  -> configured remote or LAN vision provider
  -> temporary live observation in browser; no image persistence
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
│   ├── api/
│   │   ├── http.py                # / and /api/health
│   │   ├── ws_turn.py             # text/audio/vision turn protocol
│   │   ├── vision.py              # selected-frame live observation endpoint
│   │   └── memory.py              # long-term memory CRUD
│   ├── application/
│   │   ├── behavior_orchestrator.py # General Behavior Orchestration
│   │   ├── turn_service.py        # input -> vision/memory -> LLM -> TTS
│   │   ├── conversation_orchestrator.py
│   │   ├── vision_orchestrator.py # intent planning + VisionManager
│   │   ├── memory_manager.py      # extraction, retrieval, dedup, privacy
│   │   ├── events.py              # provider-neutral turn events
│   │   └── text_stream.py         # sentence splitting and cancellation
│   ├── contracts/
│   │   ├── ws_turn.py             # text/audio/image/vision wire schemas
│   │   ├── vision.py              # live observation contracts
│   │   └── memory.py              # memory CRUD contracts
│   ├── domain/
│   │   ├── behavior.py            # capability, mode, expression contracts
│   │   ├── messages.py            # roles, bounded conversation history
│   │   ├── prompts.py             # configurable companion personality
│   │   └── speech_text.py         # TTS-safe text normalization
│   ├── ports/
│   │   ├── audio.py               # AudioPreprocessor
│   │   ├── stt.py                 # SpeechToText
│   │   ├── llm.py                 # StreamingChatModel
│   │   ├── vision.py              # StreamingVisionProvider
│   │   ├── memory.py              # repository + embedding interfaces
│   │   └── tts.py                 # StreamingTextToSpeech
│   ├── adapters/
│   │   ├── audio/pyav.py          # in-process decoding and resampling
│   │   ├── stt/sherpa_onnx_moonshine.py # default low-RAM STT
│   │   ├── stt/faster_whisper.py  # explicit compatibility fallback
│   │   ├── stt/openvino_whisper.py # optional benchmark runtime
│   │   ├── llm/ollama.py
│   │   ├── vision/ollama.py
│   │   ├── openai_compatible/chat.py
│   │   ├── openai_compatible/vision.py
│   │   ├── memory/sqlite.py
│   │   ├── memory/hashing.py
│   │   ├── tts/piper.py           # default low-memory TTS
│   │   ├── tts/sherpa_pocket.py   # cloned TTS with bounded retries
│   │   └── tts/chatterbox_clone.py # legacy explicit cloned TTS
│   └── runtime/
│       └── providers.py           # model caches, locks, adapter construction
├── data/                          # SQLite long-term memory (gitignored)
├── static/
│   ├── index.html                 # semantic shell only
│   ├── css/app.css
│   └── js/
│       ├── main.js                # browser composition root
│       ├── audio/                 # capture, VAD, WAV, playback
│       ├── camera/                # consent modes, capture, upload, context
│       ├── memory/client.js
│       ├── state/store.js
│       ├── transport/turn_socket.js
│       ├── transport/vision_api.js
│       └── ui/view.js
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
| `api/ws_turn.py` | Text/audio/vision frame order, validation, event serialization | Model or memory implementation details |
| `application/behavior_orchestrator.py` | Safety arbitration, capability composition, memory gating, response and expression guidance | Provider SDKs, WebSocket framing, camera permission |
| `application/turn_service.py` | Turn lifecycle, visual resolution, concurrency, cancellation | FastAPI, SQLite, or OpenVINO SDK types |
| `application/vision_orchestrator.py` | Visual-intent classification, frame policy, live observation | Camera permission UI or storage |
| `application/memory_manager.py` | Memory extraction, retrieval, deduplication, expiry, privacy | HTTP or raw SQL |
| `application/conversation_orchestrator.py` | Provider choice, memory context, message assembly, turn recording | Wire framing |
| `domain/` | Prompt rules, bounded messages, speech text rules | Network calls or browser state |
| `ports/` | Stable provider-neutral capabilities | Concrete SDK imports |
| `adapters/` | Sherpa-ONNX Moonshine, faster-whisper/OpenVINO alternatives, Ollama/OpenAI-compatible text/vision, SQLite, hashing embeddings, Piper/Pocket TTS, PyAV/libav | API framing or browser behavior |
| `runtime/` | Model caches, locks, construction, shutdown | Business decisions |
| `contracts/ws_turn.py` | Wire schema and protocol versioning | Provider-specific fields |
| Browser `transport/` | WebSocket lifecycle and protocol adaptation | VAD math or DOM rendering |
| Browser `audio/` | Capture, VAD, WAV encoding, playback scheduling | Conversation policy |
| Browser `camera/` | Explicit camera modes, local stream, frame capture, upload, visual cache | Model calls or memory persistence |
| Browser `memory/` | Memory API client | Raw memory decisions |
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
  sherpa-onnx, OpenVINO, Piper, Ollama, NumPy model objects, or WebSocket
  objects.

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

class StreamingVisionProvider(Protocol):
    def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        images: Sequence[VisionImage],
    ) -> AsyncIterator[str]: ...

class MemoryRepository(Protocol):
    def list_memories(self) -> list[MemoryRecord]: ...
    def save_memory(self, memory: MemoryRecord) -> None: ...
    def delete_memory(self, memory_id: str) -> bool: ...

class StreamingTextToSpeech(Protocol):
    sample_rate: int
    def stream_pcm16(self, text: str) -> Iterator[bytes]: ...
```

`TurnService` moves blocking provider calls to worker threads, serializes TTS
where required by OpenVINO, and emits a provider-neutral event stream. The
WebSocket API translates those events into the wire format.

## Shared Contracts And Configuration

- Validate inbound config, roles, history bounds, suffix, and message types at
  the WebSocket boundary.
- Centralize event discriminators and payload models in one backend contract
  module; document the same event table for browser transport tests.
- Preserve the current unversioned `/ws/turn` during migration. Add capability
  or version negotiation only through a separate approved change.
- Load environment values once into a frozen typed settings object.
- Select text and vision providers independently through `LLM_PROVIDER` and
  `VISION_PROVIDER`; both default to `ollama`.
- If `VISION_MODEL` starts with `deepseek` and `VISION_PROVIDER` is omitted,
  infer `openai_compatible` and reuse the configured LLM endpoint/key.
- OpenAI-compatible providers use bearer authentication when an API key is set
  and consume standard SSE `choices[].delta.content` chunks.
- `auto` thinking mode disables DeepSeek thinking for direct spoken responses;
  explicit `enabled` or `disabled` values override this behavior.
- Vision image inputs cross the port as typed `VisionImage` values; the
  OpenAI-compatible adapter converts them to data-URL content parts.

- Resolve filesystem paths from the project root, not import-time globals.
- Keep the tutor system prompt in `domain/prompts.py`; clients may override it
  only through the existing validated field.
- `STT_ENGINE=sherpa_onnx` is the default; `faster_whisper` is a compatibility
  fallback and `openvino` remains an optional benchmark runtime.
- `STT_MODEL` points to the local engine-specific model directory.
- Sherpa-ONNX uses Moonshine Tiny INT8 through its lazy-loaded Python API.
  The adapter owns recognizer construction, file validation, and the inference
  lock.
- Every STT adapter receives normalized 16 kHz mono PCM16 audio as a NumPy
  waveform through the shared WAV reader.
- `OPENVINO_MODEL_DIR` selects the local model directory, and
  `OPENVINO_DEVICE=CPU` is the target Cortex-A53 execution device.
- `COMPANION_LANGUAGE`, `STT_LANGUAGE`, and `STT_FALLBACK_LANGUAGE` are fixed
  to `en` in English-only mode.
- `TTS_VOICE_EN` selects the single Piper English voice.
- `TTS_ENGINE=auto` and `TTS_ENGINE=piper` use text-faithful Piper by default.
- `TTS_ENGINE=sherpa_pocket` makes experimental cloned speech explicit. The
  adapter limits reference conditioning, runs bounded seed retries, rejects
  runaway duration, and emits the same PCM16 chunks through the existing TTS
  port.
- `TTS_ENGINE=chatterbox_nano` remains an explicit legacy path but is not used
  by `auto`; the current Chatterbox librosa/Numba stack failed real clone
  warmup.

## General Behavior Orchestration

- `BehaviorOrchestrator` is the single application-level authority for deciding
  the primary behavior of a turn.
- Deterministic arbitration order is Safety, Perception, Memory control,
  Extension/learning, then general Language.
- Safety remains an active background capability even when it is not primary.
- The plan gates memory retrieval and storage, selects response language and
  screen-expression metadata, and composes capability guidance for the model.
- `text_done` carries additive `behavior_mode`, `screen_expression`, and
  `active_capabilities` fields. They must never contain private image, memory,
  or credential content.
- Robot expression and external learning-platform execution remain future
  adapters. The behavior layer must not claim those actions without confirmed
  provider output.

## Multimodal Turn Contract

- `input_mode` supports `audio` and `text`; legacy clients that omit it remain
  audio turns.
- A turn may include up to four validated JPEG/PNG/WebP attachments.
- Visual intent planning runs after text or STT produces the user message.
- Current-scene/object/read intents may request a new frame. Follow-up and
  comparison intents prefer cached frames within their TTL.
- Intent planning recognizes English and Vietnamese scene/object/read/reuse
  phrases, including explicit photo-capture requests.
- `vision_request` is sent on the same WebSocket only when visual input is
  required. The browser responds with `vision_response` containing validated
  images or an explicit unavailable reason.
- The original user question and selected images reach one vision-model request.
- Completed turns expose `model_used`; image-bearing turns must report the
  configured vision model, while ordinary turns report the text model.
- Turns with images include explicit response guidance for natural spoken scene
  descriptions, cautious interpretation, and no invented visual details.
- Text-only turns never invoke the vision model.

## Camera Modes

| Mode | Local stream | Upload/analysis behavior |
|------|--------------|--------------------------|
| Off | Stopped and cleared | Visual request offers explicit camera enable or upload |
| Ready | Active after user consent | Frames captured only for visual turns |
| Live | Active after explicit live enable | Changed frames analyzed at configured interval |

The browser retains at most three frames in memory with a server-configured
TTL. Camera Off clears this cache and the live observation. Images never pass
through the memory repository.

A pending `vision_request` with Camera Off does not monopolize microphone
input. New speech aborts that turn while preserving the VAD pre-roll; enabling
Camera Ready or Live Vision while the request is still pending immediately
captures and fulfills it.

Before an attachment enters the WebSocket or visual cache, the browser:

- accepts source uploads up to 20 MB;
- scales the longest edge to at most 1280 px for uploads;
- uses at most 960 px for Camera Ready turns and 768 px for Live Vision;
- converts the result to JPEG with decreasing quality until it is at most 4 MB.

This reduces upload bandwidth, browser draft memory, and remote vision token
cost while retaining enough detail for scene, object, and ordinary screen-text
questions.

## Memory Model

- Short-term conversation memory is browser-session state sent as bounded
  history.
- Long-term SQLite memories are limited to preference, fact, and profile items.
- Local hashing embeddings provide deterministic semantic retrieval without a
  model download. The embedding interface can later use OpenVINO or another local
  embedding provider.
- Normalization and cosine similarity deduplicate memories.
- Expired memories are excluded from retrieval; importance and recency affect
  ranking.
- Memory creation rejects likely emails, phone numbers, passwords, tokens,
  account numbers, and similar sensitive content.
- Memories may carry an optional user-controlled `name` grouping label.
- `/api/memories` supports list/filter by name, create, edit, delete, clear,
  delete-by-name, and deterministic compaction.
- Compaction removes expired rows, same-name duplicates, and rows beyond the
  configured cap. It does not call an LLM to summarize memory.

## Extension Paths

New LLM provider: implement `StreamingChatModel`, select it in the composition
root, and reuse the turn service and browser protocol.

Existing OpenAI-compatible endpoint: set `LLM_PROVIDER=openai_compatible`,
`LLM_BASE_URL`, `LLM_MODEL`, and optionally `LLM_API_KEY`. DeepSeek Flash uses
model ID `deepseek-flash`; `deepseek` and `openai` are accepted provider aliases.

New STT or TTS provider: implement the corresponding port and preserve sample
rate/format metadata on emitted audio.

New voice model: keep model loading and conditioning in a TTS adapter/runtime
cache; UI and turn orchestration remain unchanged.

New vision provider: implement `StreamingVisionProvider`; intent planning,
camera consent, and turn streaming remain unchanged.

New memory backend or embedding model: implement `MemoryRepository` or
`EmbeddingProvider`; memory policy and UI contracts remain unchanged.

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
| Keep camera frames client-session-only | Satisfies privacy goals while preserving follow-up visual context |
| Use server-driven visual intent | Voice questions are classified only after STT, and one multimodal request keeps image + question aligned |
| Persist long-term memories only | Avoids storing raw conversation or images by default |
| Use local hashing embeddings initially | Provides zero-download semantic retrieval behind a replaceable interface |
| Keep provider selection in runtime configuration | Allows Ollama, DeepSeek, or another compatible endpoint without application/browser changes |
| Normalize image inputs at the vision port | Prevents provider-specific base64/data-URL assumptions from leaking into orchestration |
| Use Sherpa-ONNX Moonshine Tiny as default STT | Rejected auto-loading MLX/PyTorch; kept the same port while reducing measured peak RSS and decode time, with faster-whisper retained as an explicit fallback |
| Keep Sherpa-ONNX Pocket TTS explicit | Chatterbox failed on the installed librosa/Numba stack; Pocket text fidelity passed after preserving 250 ms of leading reference context, while Piper remains the lower-memory default |

These decisions are now represented in code and covered by the baseline test
suite.

See `docs/stt-sherpa-onnx-evaluation.md` for the measured accuracy, speed, and
memory comparison that led to the Sherpa-ONNX default.

See `docs/tts-sherpa-pocket-evaluation.md` for the cloned-voice smoke results
and the remaining Cortex-A53 memory/performance gate.

## Non-Goals

- No microservices, message broker, authentication, or cloud dependency.
- No cloud storage or remote image analysis by default.
- No framework or TypeScript migration without a separate measured decision.
- No change to VAD thresholds, TTS chunking, playback scheduling, or wire
  payloads as part of a structural-only refactor.
- No full-duplex model redesign until the current turn architecture is covered
  by regression tests and an approved feature design.
