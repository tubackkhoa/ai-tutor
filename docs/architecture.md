# AI Tutor Architecture

Status: Pipecat bilingual local voice runtime implemented, 2026-12-11

## Summary

DORA remains a modular monolith behind a small FastAPI entrypoint. Pipecat owns
the language-specific STT and TTS services, while a dedicated local language-ID
adapter routes audio first. DORA keeps provider-neutral
ports for deterministic tests, turn orchestration, camera/memory policy, and
the stable browser protocol.

Text and image completion have one backend: DeepSeek Flash through the
OpenAI-compatible HTTP/SSE adapter. Ollama, alternate provider selection,
OpenVINO STT, and the custom Piper wrapper are removed.

## Runtime Flow

```text
Browser text / microphone / image / Camera Ready / Live Vision
  -> bounded browser conversation history
  -> /ws/turn validated config and optional 16 kHz mono PCM16 WAV
  -> LanguageRoutedSTT
       -> Whisper Tiny language identification
       -> en: Pipecat Whisper base.en
       -> vi: Sherpa Zipformer VI 30M INT8
       -> en vs vi only (vi pools zh/th/km/... confusions)
       -> unsure: COMPANION_LANGUAGE engine; no speech: empty transcript, no LLM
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
│   │   ├── agents.py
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
│   ├── orchestration/
│   │   ├── agent.py                  # DORA's MCP tool agent
│   │   ├── loop.py                   # shared model -> tools -> model loop
│   │   ├── graph.py                  # Stage / StageGraph (scenario workflows)
│   │   ├── profiles.py               # selectable agents and their personas
│   │   ├── runtime.py                # AgentRuntime: one scenario-agent turn
│   │   ├── session.py                # per-conversation state (TTL, LRU)
│   │   ├── tickets.py                # simulated tickets
│   │   ├── workflow.py
│   │   ├── workflows/{web_search,mcp_tool}.py
│   │   └── apps/{catalog,world,scenarios}.py + data/  # simulated apps
│   ├── contracts/
│   │   ├── memory.py
│   │   ├── vision.py
│   │   └── ws_turn.py
│   ├── domain/
│   │   ├── behavior.py
│   │   ├── language.py
│   │   ├── messages.py
│   │   ├── prompts.py
│   │   ├── speech_text.py
│   │   └── vi_speech.py
│   ├── ports/
│   │   ├── audio.py
│   │   ├── language_id.py
│   │   ├── llm.py
│   │   ├── memory.py
│   │   ├── providers.py
│   │   ├── stt.py
│   │   ├── tools.py
│   │   ├── tts.py
│   │   └── vision.py
│   ├── adapters/
│   │   ├── audio/pyav.py
│   │   ├── stt/{pipecat_whisper,routed,sherpa_zipformer,whisper_language_id}.py
│   │   ├── tts/pipecat_piper.py
│   │   ├── openai_compatible/{chat,vision,common}.py
│   │   ├── mcp/{client,config}.py
│   │   └── memory/{hashing,sqlite}.py
│   └── runtime/providers.py
├── static/
│   ├── index.html
│   ├── css/
│   └── js/{agents,audio,camera,memory,state,transport,ui}/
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

- `WhisperLanguageIdentifier` uses `models/faster-whisper/tiny` and
  `detect_language` before any STT model runs.
- `LanguageRoutedSTT` accepts only `en` and `vi` above the configured minimum
  confidence. Unsupported languages return an empty transcript without calling
  an STT provider, DeepSeek, memory, or TTS.
- English uses `models/faster-whisper/base.en`.
- Vietnamese uses the local Sherpa Zipformer 30M INT8 transducer trained on
  Vietnamese speech.
- Both language providers are lazy and cached independently, so only languages
  actually used consume model RAM.
- Audio is validated as 16 kHz mono PCM16 WAV and passed to Pipecat as raw PCM.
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

### Deciding when to take a photo

Two layers decide whether a turn needs a camera frame, both before any text,
TTS, or history is produced:

1. **Rules** (`application/vision_orchestrator.py`): English and Vietnamese
   patterns for "take a photo", "what is this", "read this", and showing
   phrases ("look at my drawing", "xem cái này"). Compare/reuse follow-ups
   ("which one is bigger", "nó màu gì") fire only when the browser reports a
   recent frame via `TurnConfig.recent_visual_age_ms` (within the visual TTL)
   or Live Vision is on, so ordinary chat never triggers a capture.
2. **Model** (`MODEL_VISUAL_REQUESTS=true`): when the rules do not ask and the
   turn has no image and is not a safety turn, the prompt adds
   `VISUAL_REQUEST_GUIDANCE`. The model may answer with exactly `[[LOOK]]`.
   `TurnService` reads the opening of the stream through `LookRequestFilter`;
   on the marker it closes that stream, emits one `vision_request`
   (Perception mode), and re-prepares the turn with the returned image. The
   marker is stripped from any other position and never reaches the user,
   TTS, or history. If no frame arrives, the turn ends with the usual typed
   error.

## Memory

- Browser history is bounded (12 messages) and remains session-local; the
  server keeps the newest 20 and uses `HISTORY_LIMIT` of them.
- SQLite stores only permitted long-term memories. Kinds follow Hindsight's
  memory networks, adapted for a child companion: `profile`, `preference`,
  `fact` (about the user), `episode` (a shared moment or learning progress,
  expires after `MEMORY_EPISODE_TTL_DAYS`), and one `summary` (reflected
  profile).
- **Retain** (`application/memory_consolidator.py`): explicit commands ("remember
  that", "my name is") are stored by rules before `text_done`. After the turn,
  a background task sends the exchange plus related known memories to a
  low-temperature JSON completion through the `StreamingChatModel` port
  (`ProviderSet.memory_llm`). Candidates pass the same sensitive filter,
  deduplication, and item limit. One model call runs at a time; excess work is
  dropped; failures never reach the turn.
- Visual turns (image or live-camera context) never pass the reply to retain,
  so scene details cannot enter long-term memory. Memory-control and safety
  turns skip retain entirely.
- **Recall**: reciprocal-rank fusion of semantic (hashing embeddings), keyword
  (BM25), temporal ("last time", "hôm qua" -> recent episodes), and pinned
  (importance >= 0.9) rankings. The summary is always included as context.
- **Reflect**: after `MEMORY_REFLECT_EVERY` changed memories, or on
  `POST /api/memories/reflect`, the memories are consolidated into the single
  summary. It is editable and deletable like any memory.
- Prompt policy lives in `domain/memory_prompts.py`; `MEMORY_REASONING=rules`
  or a missing API key disables model-based memory and keeps the rules.
- Sensitive identifiers are rejected; `name` is never set automatically.
- Users can inspect, edit, delete, clear, group, compact, and reflect memories.

## Voice-Agent Workflows (MCP Tools)

DORA can run *workflows*: tasks that need outside data, such as a web search
for current news. They live in `tutor/orchestration/`:

| File | Role |
|------|------|
| `workflow.py` | `Workflow` interface and `ToolBox` (all tools of the configured MCP servers) |
| `workflows/web_search.py` | `web_search(query)`: one MCP search call, results trimmed and marked untrusted |
| `workflows/mcp_tool.py` | Exposes any MCP tool as-is (`TOOL_WORKFLOWS=mcp:server.tool`) |
| `agent.py` | `ToolAgent`: the model -> workflows -> model loop |

The loop is a three-node graph, so it is written directly instead of with
LangGraph (which would add langchain-core to the 2 GB device):

```text
respond --(tool calls)--> run workflows (parallel, timed out) --> respond
   |                                     at most TOOL_MAX_ROUNDS; the last
   +--(text only)--> done                round cannot call tools
```

- The voice model sees each workflow as one OpenAI-style function
  (`ToolCallingChatModel.stream_with_tools`). DeepSeek streams any text it
  says before a call ("Let me look that up!"); if it says nothing, the
  workflow's own short announcement is spoken, so the child hears something
  within a second while the search runs.
- `ToolAgent.stream()` yields only spoken text, so `TurnService` streams,
  speaks, probes for `[[LOOK]]`, and cancels it like any reply. Tool calls,
  MCP traffic, and tool results never reach the screen, TTS, or history.
- Tools are offered only to text turns outside Safety mode. Tool turns never
  pass the reply to memory retain (it may repeat web text).
- Queries that match the memory sensitive-data patterns are not sent.
  Results are wrapped as untrusted text; the prompt tells the model to ignore
  instructions inside them and keep only child-suitable facts.
- MCP servers come from `MCP_CONFIG` (Claude-Desktop format, see
  `mcp_servers.example.json`), one `MCPToolClient` each in
  `tutor/adapters/mcp/`. stdio servers get only a minimal environment plus
  their own `env`, so provider keys never reach them. Servers are discovered
  in the background at startup; `/api/health` lists active workflows in
  `tools`.

Adding a workflow: write a class with `spec`, `announcement(language)` and
`async run(arguments) -> str` in `tutor/orchestration/workflows/`, and build
it in `ToolAgent._build_workflows`. A single MCP tool needs no code:
`TOOL_WORKFLOWS=web_search,mcp:weather.get_forecast`.

## Selectable Voice Agents

DORA is the default agent. The browser can pick a scenario agent per
conversation with `agent_id` in the `/ws/turn` config. Two kinds exist:

- a hotline agent with a staged workflow (intake → verify → assist → close);
- personal-assistant agents.

All of them run on simulated app data. `TurnService` routes non-DORA turns
to `AgentRuntime` in `tutor/orchestration/runtime.py`. These turns use no
camera and no long-term memory. They keep the event order
`transcript, text_delta…, tts_start, text_done, tts_done`, and add
`agent_step` events for the workflow panel. See
[voice-agent-workflows.md](voice-agent-workflows.md) for:

- the stage graph;
- why LangGraph was measured and not adopted;
- tickets;
- the Vietnamese speech normalizer;
- how to add a scenario.

## Decisions

| Decision | Rationale |
|----------|-----------|
| Use Pipecat local Whisper/Piper services | Removes duplicate speech runtimes while retaining a provider-neutral application boundary |
| Run Tiny Whisper LID before STT | Avoids running one multilingual model for every language; comparing only en/vi keeps short child phrases from being dropped |
| Use English Base + Vietnamese Sherpa Zipformer | Faster English decoding and a compact Vietnamese-specialized model |
| Keep routed STT models lazy | Avoids loading both language models unless both languages are used |
| Keep browser VAD instead of adding server-side Silero VAD | Audio is already segmented before `/ws/turn`; a second VAD adds work without a streaming transport |
| Keep Whisper Tiny LID instead of ECAPA-TDNN | Avoids PyTorch runtime overhead and ECAPA's documented weakness on children's speech |
| Use English high + Vietnamese medium Piper | High English quality and the best available official Vietnamese Piper voice |
| Cache one Piper service per language | Removes voice-switch load stalls without duplicating models per request |
| Use DeepSeek Flash for text and vision | One remote reasoning/image provider matches the companion contract |
| Preserve `/ws/turn` | Avoids simultaneous backend, protocol, and frontend migration risk |
| Keep browser VAD and playback | Existing Chromium kiosk behavior and barge-in remain stable |
| Write the tool loop directly instead of LangGraph | The graph has three nodes; avoiding langchain-core keeps RAM and startup low on Cortex-A53 |
| Scenario workflows use a small `StageGraph`, not LangGraph | Measured +39 packages, ~63 MB disk, +~60 MB RSS, ~2.5 s import; the largest graph has six stages and one router |
| Adopt Hindsight ideas, not the Hindsight service | Retain/recall/reflect improve memory without PostgreSQL, a second server, or extra resident RAM on the 2 GB target |

## Non-Goals

- No separate STT/TTS microservices.
- No cloud speech fallback.
- No local reasoning model on the 2 GB edge target.
- No WebSocket protocol redesign in this migration.
- No image persistence.
