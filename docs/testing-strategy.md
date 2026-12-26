# Testing Strategy

Status: Pipecat bilingual suite implemented, 2026-12-11

## Objective

Protect the observable voice-turn contract while the implementation is split
into modules. The highest-value tests cover streaming order, cancellation,
audio format, provider failures, and Ubuntu ARM64 integration. Most tests must
run without downloading models or calling DeepSeek.

## Current Coverage

The suite covers Whisper language identification, English/Vietnamese STT
routing, Sherpa Zipformer frame translation, unsupported-language no-op
behavior, bounded history, PyAV/libav, Pipecat STT/TTS frame translation,
DeepSeek Chat Completions SSE, bearer auth,
vision data URLs, provider configuration, anonymous WebSocket turns,
visual-intent requests, image responses, missing-image rejection,
health/static responses, WAV/VAD/barge-in, camera permission failure,
visual-context reuse/expiry, SQLite memory deduplication/retrieval/privacy/CRUD,
and memory UI API calls. Application tests use fake providers and temporary
databases.

Still missing: real hardware camera/model smoke tests, dependency locking, and
measured Ubuntu ARM64 multimodal latency/resource baselines.

## Test Pyramid

| Layer | Scope | Runtime | Required for |
|-------|-------|---------|--------------|
| Unit | Prompts, history, intent classification, memory ranking/dedup, WAV/VAD | Seconds | Every pure-logic change |
| Adapter contract | PyAV/libav, Pipecat Whisper/Piper frame translation, DeepSeek SSE, SQLite against fakes/mocks | Seconds | Provider changes |
| Integration | `/ws/turn`, vision request/response, memory APIs, real ASGI stack | Seconds | Any route/orchestration change |
| Browser | Camera consent/modes, visual cache, WAV/VAD/playback, transport, memory client | Fast and deterministic | Frontend changes |
| Hardware smoke | Real multilingual Pipecat Whisper/Piper, DeepSeek, camera, mic, speakers | Manual/Ubuntu ARM64 | Before releases |

## Critical Regression Cases

### Turn Protocol

- Empty binary audio returns `empty_transcript`.
- Empty transcription returns `empty_transcript` and never starts TTS.
- `transcript` arrives before the first assistant `text_delta`.
- Deltas concatenate exactly to `text_done.reply`.
- `tts_start` arrives before the first binary chunk and carries the real rate.
- Binary chunks are little-endian PCM16 with no WAV header.
- `text_done` and `tts_done` each arrive exactly once on success.
- Provider errors emit a typed error event and close queued work.
- Text-only ordinary conversation never emits `vision_request`.
- A provisional (`await_commit`) audio turn is transcribed before the commit,
  and emits nothing (errors included) when cancelled.
- A reply the model starts early (before the commit or the safety verdict) sends
  no event, speaks nothing, runs no tool and touches no memory or scene until
  both are decided; an unsafe verdict never leaks it (`test_early_reply.py`).
- A slow sentence-level TTS speaks a long sentence in clause pieces whose
  concatenation is the whole sentence.
- Visual intent emits one request and uses the returned image with the original text.
- Missing image emits an explicit error and never calls the vision model.
- A model reply of exactly `[[LOOK]]` emits one `vision_request`, streams the
  vision answer, and never leaks the marker; safety turns never offer it.
- A follow-up reuses a frame when the browser reports a fresh
  `recent_visual_age_ms`; stale or missing ages do not trigger reuse.

### Provider Integration

- Only `deepseek-flash` can be selected for text and vision.
- DeepSeek text streaming uses standard SSE chunks and ignores reasoning-only fields.
- DeepSeek vision sends base64 images as data-URL content parts.
- Configured API keys use bearer auth and are never exposed.

### General Behavior Orchestration

- Safety overrides ordinary conversation and disables memory retrieval/storage.
- Explicit “do not remember” requests disable both retrieval and storage.
- Visual intent selects Perception and retains the existing frame-request flow.
- Learning intent activates Extension synergy with encouraging expression.
- Vietnamese input selects Vietnamese response guidance.
- English input selects English response guidance.
- `text_done` orchestration metadata contains no private content.

### Vision And Camera

- English and Vietnamese photo-capture/scene/object/follow-up prompts classify as visual intent.
- Non-visual chat (general knowledge, feelings, stories) never classifies as visual intent.
- Prompt changes to `VISUAL_REQUEST_GUIDANCE` need a live check against a
  held-out set of "needs a photo" / "does not" phrases in both languages;
  record the score in the change description.
- Camera remains off until an explicit user action.
- Permission denial leaves camera mode off and reports an upload fallback.
- Camera Ready captures only for visual turns.
- A pending camera request remains interruptible by new speech and cannot leave
  the microphone permanently blocked.
- Enabling Camera Ready after a pending visual request captures and fulfills
  that request.
- Large uploads preserve aspect ratio, cap the longest edge at 1280 px, and
  remain below the 4 MB attachment limit.
- Camera Ready and Live Vision use bounded JPEG dimensions before caching or
  sending.
- Follow-up visual intent reuses a fresh cached image without another capture.
- Cached images expire according to TTL.
- Live Vision analyzes selected changed frames at configured intervals.
- Camera Off immediately stops tracks and clears temporary visual context.
- Multiple images are forwarded when a comparison plan requests them.
- Image-bearing turns call the vision provider and leave the text provider untouched; `model_used` is asserted.

### Memory

- Sensitive patterns are rejected.
- Similar facts update/deduplicate rather than creating duplicates.
- Named memories can be filtered and deleted without affecting other names.
- Compaction removes expired rows, same-name duplicates, and over-limit rows.
- Search ranks only active, unexpired relevant memories.
- User can list, edit, delete, and clear memories.
- Raw short-term conversation and camera images are not persisted in SQLite.
- Retain parses only valid JSON candidates, caps importance, never sets `name`,
  and filters sensitive text; provider failure or timeout never breaks a turn.
- Visual turns never pass the reply to retain; memory-control turns skip it.
- Recall fuses semantic, keyword, temporal, and pinned rankings; the reflected
  summary is unique and always present in context.
- Recall also follows shared entities, named days, and events in the next 36 h.
- `scripts/eval_memory.py` measures recall on `tests/fixtures/memory_eval_vi.json`;
  tune on its tune half only. A unit test guards the held-out numbers.
- With either embedder, someone else never gets an `ask` or `private` memory from
  any ranking, and a change of embedder keeps every memory.
- A newer fact replaces the memory it contradicts; "forget" removes only
  memories the model was shown.

### Scene And Owner

- Noise ratio matches a known background/voice mix; reminders are rate limited.
- Nothing is embedded before enrollment; the profile file is private, deletable.
- Another speaker's turn neither reads nor writes memories.
- A noisy turn without words is answered through the LLM; a quiet one is not.
- DORA speaks first only about a lasting mood of the owner, once, and stays
  silent when the picture disagrees; nothing of it is remembered.
- With an enrolled voice, other speakers get `reason: not_owner` and no LLM call.
- Steady background noise alone never becomes a turn (browser VAD).
- A loud sound that is no voice does not pause the reply; without the voice
  model loudness alone still does (`speech_gate.test.js`, `vad.test.js`).
- Barking after the last word does not hold an utterance open; a voice hardly louder
  than a fan still makes a turn; in a quiet room the voice model cannot drop a soft
  voice (`vad.test.js`).
- Unknown or malformed messages between the test page and the conversation page are
  ignored; without test controls nothing of either is loaded or sent
  (`test_controls.test.js`, `test_admin.py`).

### History And Configuration

- History is capped at the last six messages or a stricter validated limit.
- Only allowed message roles and string content cross the boundary.
- Invalid JSON, missing config, malformed suffix, and oversized audio are
  rejected deterministically.
- Custom system prompt behavior remains compatible with the current client.

### Audio And TTS Text

- A 16 kHz mono PCM16 WAV skips decoding and resampling.
- Non-16 kHz or non-WAV input uses the in-process PyAV adapter.
- The runtime selects Pipecat models without importing Pipecat or model runtimes
  into application modules.
- Whisper Tiny identifies language before any STT model is loaded for a turn.
- English routes to Pipecat `base.en`; Vietnamese routes to Sherpa Zipformer.
- Unsupported languages and detections below `LID_MIN_CONFIDENCE` return an
  empty transcript without invoking STT, DeepSeek, memory, or TTS.
- STT providers load lazily per language and remain cached after first use.
- Markdown, URLs, emojis, repeated punctuation, and non-TTS prefixes are
  normalized as currently intended.
- Sentence splitting flushes on punctuation and final input boundaries.
- Vietnamese speech is routed to the Vietnamese Piper voice; unsupported scripts
  remain excluded and screen-only explanation prefixes stay out of audio.
- Pipecat Piper is the default TTS; the optional cloned voice
  (`TTS_ENGINE=vieneu_clone`) must preserve the same sentence-level streaming,
  shared sample-rate propagation, and PCM16 framing.

### Child Safety

- Bilingual rules find self-harm, abuse, danger now, sexual content,
  dangerous instructions, risky activity, violent content, bullying,
  distress, private details, and unkind language.
- Everyday child talk ("con lạc đà", "bị đánh thức", "guns in Fortnite",
  "is raw dough unsafe?") never gets a support or redirect reply.
- Clear crises skip the classifier; ambiguous and sad turns reach it; the
  classifier may escalate but never soften; timeouts keep careful guidance.
- Support and redirect replies stream, speak, and keep event order
  (`text_done` after `tts_start`, before `tts_done`), never call the model,
  and store no memory; a reply whose TTS yields no audio still finishes.
- Without LangGraph the same rules and fixed replies apply.

### Dialogue Flow And Recognition

- Each kind of sentence gets its step; safety wins; exactly one behaviour with a reason.
- Told to stop: no model call and no speech. `turn_info` never holds the words.
- Refusal, worry, break, story and game last as long as they should, no longer, and a
  planned turn that may not count changes nothing.
- Unsure voice plus the owner's face opens memories only when both agree and nobody
  else is around; an unsure turn stores nothing.
- A look to recognize someone sends no picture to the AI and never opens the camera.

### Cloned Voice

- Profiles set the sample rate and voice layout; a missing or invalid
  profile, or a missing package, keeps Piper.
- Cloned audio is little-endian PCM16; stopping playback closes the engine
  stream; engine errors become provider errors.
- Language routing sends listed languages to the clone, resampled to the
  fallback rate, and the rest to Piper.
- Enrollment keeps only the chosen segments, cuts pauses and clipped frames,
  normalizes level, and `--tempo` speeds speech up without changing pitch.

### Voice Transcript Gate

- Filler, sound captions, loops, known Whisper phrases, foreign scripts, and
  low-confidence transcripts end a voice turn with `empty_transcript` and no
  LLM call; short real answers and typed text are always answered.
- STT adapters report mean token log-probability; the router adds the routed
  language and LID confidence.

### Voice-Agent Workflows

- A plain answer streams without running tools.
- A tool call runs the workflow, speaks an announcement when the model said
  nothing first, and streams the answer; deltas still equal `text_done.reply`.
- Tool failures, unknown tools, invalid JSON, and sensitive queries return a
  note to the model instead of raising, and the turn still ends normally.
- The last round cannot call tools, so every turn ends with an answer.
- Safety turns never offer tools.
- The MCP client works against a real stdio server (`tests/fixtures/`), keeps
  working after a tool error, and does not leak provider keys to the server.
- Config `${VAR}` expansion skips servers whose variables are missing.

### Cancellation And Barge-In

- Client stop-audio closes the active turn and stops scheduled playback.
- Barge-in invalidates the old turn before sending the new turn.
- Late events from an older turn are ignored by the browser.
- WebSocket disconnect stops LLM streaming, Pipecat TTS generation, and queued
  sentences.
- A failed provider cannot leave an asyncio task or queue shutdown hung.
- Socket close finalization waits for pending async message handlers.
- A missed Web Audio `onended` callback cannot leave the microphone blocked.

### Browser Compatibility

- AudioContext is unlocked from the microphone user gesture in Chromium.
- The same unlocked context is reused across streamed replies.
- Visibility loss discards partial VAD audio and does not submit it.
- AudioWorklet fallback to ScriptProcessor still captures frames.
- Pause/resume and session teardown release media tracks and nodes.
- The session closes after a goodbye was heard, after 5 idle minutes, and after 60 s
  with nobody in Live Vision; not when someone talks, types or stops the goodbye.
- With a PIN set, every route that changes a profile answers 423 until this browser
  gave the PIN; it locks again after 15 minutes, a logout or a restart.
- Each change of a setting is in the history once, with nothing secret; refused or
  empty changes are not, and a history that cannot be written blocks nothing.
- The age group is per account, survives a restart, and cannot be changed by words.

## Test Design

- Define fakes for all provider ports after Priority 2.
- Use FastAPI/Starlette `TestClient.websocket_connect` for protocol tests.
- Use `httpx.MockTransport` for DeepSeek SSE streaming and failure tests.
- Generate short deterministic WAV data in fixtures instead of committing
  private speech.
- Export pure browser VAD/WAV helpers as ES modules for Node tests.
- Inject fake `getUserMedia`, fetch, and provider interfaces for camera/memory tests.
- Use Playwright or the Codex browser tooling only for browser integration; use
  unit tests for deterministic state-machine cases.
- Keep a separate opt-in hardware marker/suite for real Pipecat STT/TTS.

## Tooling

- Python: `pytest`, FastAPI test client, and `httpx.MockTransport`.
- Browser: Node's built-in test runner for pure modules; Playwright remains the
  next step for Chromium audio lifecycle coverage.
- Coverage: prioritize domain/application boundaries, not a project-wide
  percentage that encourages model-loading tests.

## Commands

```bash
python -m pytest -q
python -m pytest tests/unit/test_speech_text.py
python -m pytest tests/contract/test_pipecat_whisper_adapter.py
python -m pytest tests/integration/test_ws_turn.py
node --test tests/browser/*.test.js
```

The current browser tests use `.test.js` under `package.json` with
`"type": "module"`:

```bash
node --test tests/browser/*.test.js
```

The hardware smoke suite must be documented separately and remain opt-in.

## Performance And Compatibility Baseline

Record on the reference Ubuntu ARM64 machine:

- model load/warmup duration;
- transcript event delay after audio frame;
- first assistant text delay;
- first PCM chunk delay;
- barge-in to audio stop delay;
- idle and active memory;
- successful session in Chromium and Chromium kiosk with both voice files.

After each streaming refactor, compare against that baseline. A structural
refactor should not intentionally change latency, VAD thresholds, sentence
chunking, or playback timing.
