# AI Tutor Architecture

Status: Pipecat bilingual local voice runtime implemented, 2026-12-11

## Summary

DORA remains a modular monolith behind a small FastAPI entrypoint. Pipecat owns
the local STT/TTS service implementations, while DORA keeps provider-neutral
ports for deterministic tests, turn orchestration, camera/memory policy, and
the stable browser protocol.

Text and image completion have one backend: DeepSeek Flash through the
OpenAI-compatible HTTP/SSE adapter. Ollama, alternate provider selection,
custom Whisper adapters, OpenVINO STT, and the custom Piper wrapper are removed.

## Runtime Flow

```text
Browser text / microphone / image / Camera Ready / Live Vision
  -> bounded browser conversation history
  -> /ws/turn validated config and optional 16 kHz mono PCM16 WAV
  -> PipecatWhisperSTT
       -> Pipecat WhisperSTTService
       -> multilingual Faster Whisper large-v3 float32, local CPU
  -> normalize transcript
  -> BehaviorOrchestrator
       -> English/Vietnamese dominant-language detection
       -> safety, perception, memory, learning, and conversation arbitration
  -> visual intent request/reuse when needed
  -> ConversationOrchestrator and local SQLite memory
  -> DeepSeek Flash streaming completion
  -> text_delta immediately
  -> sentence splitter
  -> PipecatPiperTTS
       -> English Piper voice or Vietnamese Piper voice
       -> Pipecat PiperTTSService
  -> tts_start + 22.05 kHz little-endian PCM16 chunks
  -> browser Web Audio scheduling
  -> text_done + tts_done
```

The browser still sends one JSON configuration frame and then one binary audio
frame. The backend still emits the existing ordered JSON events and raw PCM16
audio without a WAV header.

## Boundaries

```text
api -> application -> ports
 |         |           ^
 v         v           |
contracts domain      adapters
              ^          ^
              |          |
          runtime/composition
```

- `api` owns FastAPI routes, WebSocket framing, validation, and serialization.
- `application` owns turn lifecycle, behavior arbitration, visual resolution,
  memory policy, history assembly, and sentence-level TTS scheduling.
- `ports` contain no Pipecat, DeepSeek, OpenVINO, browser, SQLite, or FastAPI
  types.
- `adapters` own Pipecat service construction and frame translation, DeepSeek
  SSE parsing, PyAV, SQLite, and hashing embeddings.
- `runtime/providers.py` is the only concrete provider composition root.
- `domain` owns bilingual language detection, prompts, history rules, behavior
  contracts, and TTS-safe text.

Pipecat SDK objects and frames never cross into application or browser code.
The voice adapters expose only the existing `SpeechToText` and
`StreamingTextToSpeech` ports.

## Folder Structure

```text
.
├── app.py
├── tutor/
│   ├── main.py
│   ├── config.py
│   ├── api/
│   │   ├── http.py
│   │   ├── memory.py
│   │   ├── vision.py
│   │   └── ws_turn.py
│   ├── application/
│   │   ├── behavior_orchestrator.py
│   │   ├── conversation_orchestrator.py
│   │   ├── events.py
│   │   ├── memory_manager.py
│   │   ├── text_stream.py
│   │   ├── turn_service.py
│   │   └── vision_orchestrator.py
│   ├── contracts/
│   │   ├── memory.py
│   │   ├── vision.py
│   │   └── ws_turn.py
│   ├── domain/
│   │   ├── behavior.py
│   │   ├── language.py
│   │   ├── messages.py
│   │   ├── prompts.py
│   │   └── speech_text.py
│   ├── ports/
│   │   ├── audio.py
│   │   ├── llm.py
│   │   ├── memory.py
│   │   ├── providers.py
│   │   ├── stt.py
│   │   ├── tts.py
│   │   └── vision.py
│   ├── adapters/
│   │   ├── audio/pyav.py
│   │   ├── stt/pipecat_whisper.py
│   │   ├── tts/pipecat_piper.py
│   │   ├── openai_compatible/{chat,vision,common}.py
│   │   └── memory/{hashing,sqlite}.py
│   └── runtime/providers.py
├── static/
│   ├── index.html
│   ├── css/
│   └── js/{audio,camera,memory,state,transport,ui}/
├── tests/{unit,contract,integration,browser}/
└── docs/
```

## Provider Ports

```python
class SpeechToText(Protocol):
    def warmup(self) -> None: ...
    async def transcribe(self, wav_path: Path) -> str: ...

class StreamingTextToSpeech(Protocol):
    sample_rate: int
    def warmup(self) -> None: ...
    def stream_pcm16(self, text: str) -> AsyncIterator[bytes]: ...
```

STT and TTS are asynchronous at the port boundary. `TurnService` no longer
needs a custom TTS worker thread or blocking audio queue. Two asyncio tasks
stream provider events into one serialized event queue:

- LLM text deltas and complete TTS sentences;
- Pipecat Piper audio chunks and TTS lifecycle events.

Cancellation cancels both tasks, closes the sentence queue, and prevents late
audio from escaping the turn.

## Pipecat Adapters

### STT

- `PipecatWhisperSTT` lazily constructs `WhisperSTTService`.
- The model directory must be a multilingual CTranslate2 model. English-only
  `.en` models are invalid for Vietnamese.
- Default: `models/faster-whisper/large-v3`, `float32`.
- `int8_float32` is the practical high-quality fallback; `int8` trades more
  accuracy for lower memory and latency.
- Audio is validated as 16 kHz mono PCM16 WAV and passed to Pipecat as raw PCM.
- `STT_LANGUAGE=auto` lets Whisper detect English/Vietnamese per turn.
- Pipecat `ErrorFrame` values become provider-neutral errors.
- The optional MLX import is bypassed on headless macOS so Faster Whisper can
  still run on CPU; Ubuntu ARM64 does not take that path.

### TTS

- `PipecatPiperTTS` lazily creates one `PiperTTSService` per language and caches
  both voices.
- English voice: `en_US-lessac-high`.
- Vietnamese voice: `vi_VN-vais1000-medium`.
- Voice selection is deterministic from the completed sentence text.
- Every completed sentence is synthesized independently, preserving
  first-audio latency.
- Both voice configs must advertise the same sample rate because the WebSocket
  turn sends one `tts_start.sample_rate`.
- Pipecat audio frames are reduced to raw bytes at the adapter boundary.

## DeepSeek Boundary

- `DEEPSEEK_MODEL` accepts only `deepseek-flash`.
- Text and image calls share one base URL, model, and API key.
- The adapter calls Chat Completions with SSE streaming.
- Only standard `choices[].delta.content` reaches the application.
- Thinking/reasoning-only fields are never returned to users or TTS.
- Local model files and provider SDK objects stay out of application code.

## Bilingual Language Policy

- `tutor/domain/language.py` detects the dominant supported language using
  Vietnamese characters and deterministic word signals.
- `COMPANION_LANGUAGE=auto` uses English only as the fallback for ambiguous
  empty or very short input.
- `BehaviorDecision.response_language` is selected per turn.
- Behavior guidance instructs the model to answer in the detected language and
  mirror the dominant language when the child mixes English and Vietnamese.
- TTS cleans Markdown/URLs and suppresses scripts neither Piper voice supports.

## General Behavior Orchestration

`BehaviorOrchestrator` remains the only application-level behavior authority.
Its deterministic priority is:

1. Safety.
2. Perception.
3. Memory control.
4. Learning/extension.
5. General language.

Session continuity, expression, and capability synergy are composed across the
selected behavior. Safety remains active in the background. The orchestrator
does not call Pipecat, DeepSeek, browser APIs, or storage.

## WebSocket Compatibility

Preserved:

- `/`, `/api/health`, and `/ws/turn`;
- one JSON config frame followed by binary audio for audio turns;
- `transcript` before assistant `text_delta`;
- `tts_start` before the first binary audio chunk;
- little-endian PCM16, one channel, with the advertised sample rate;
- `text_done` and `tts_done`, plus typed errors;
- `vision_request` / `vision_response` on the same socket;
- disconnect, stop-audio, barge-in, and queue shutdown behavior.

## Vision And Privacy

- Camera and microphone require explicit user actions.
- Camera Off / Ready / Live states remain visible with immediate controls.
- Frames are selected and resized in the browser before upload.
- Visual frames are browser-session-only and never enter SQLite memory.
- Text-only turns do not call the image model.
- Image-bearing turns use DeepSeek Flash with the original user question.

## Memory

- Browser history is bounded and remains session-local.
- SQLite stores only permitted long-term preference, fact, and profile items.
- Hashing embeddings provide local semantic retrieval without model downloads.
- Sensitive identifiers are rejected.
- Users can inspect, edit, delete, clear, group, and compact memories.

## Decisions

| Decision | Rationale |
|----------|-----------|
| Use Pipecat local Whisper/Piper services | Removes duplicate speech runtimes while retaining a provider-neutral application boundary |
| Use multilingual Whisper large-v3 with float32 by default | Maximizes English/Vietnamese transcription accuracy |
| Keep int8_float32 and Base as documented fallbacks | Allows measured memory/latency tradeoff when full precision is impractical |
| Use English high + Vietnamese medium Piper | High English quality and the best available official Vietnamese Piper voice |
| Cache one Piper service per language | Removes voice-switch load stalls without duplicating models per request |
| Use DeepSeek Flash for text and vision | One remote reasoning/image provider matches the companion contract |
| Preserve `/ws/turn` | Avoids simultaneous backend, protocol, and frontend migration risk |
| Keep browser VAD and playback | Existing Chromium kiosk behavior and barge-in remain stable |

## Non-Goals

- No separate STT/TTS microservices.
- No cloud speech fallback.
- No local reasoning model on the 2 GB edge target.
- No WebSocket protocol redesign in this migration.
- No image persistence.
