# Testing Strategy

Status: baseline suite implemented, 2026-12-07

## Objective

Protect the observable voice-turn contract while the implementation is split
into modules. The highest-value tests cover streaming order, cancellation,
audio format, provider failures, and Apple Silicon integration. Most tests must
run without downloading models or starting Ollama.

## Current Coverage

The baseline suite now covers domain text rules, bounded history, the FFmpeg
fast path, Ollama NDJSON streaming, the anonymous WebSocket turn contract,
empty input, invalid history, health/static responses, WAV encoding,
downsampling, VAD completion, and barge-in. All application tests use fake
providers and avoid loading MLX models.

Still missing: real-browser Playwright scenarios, dependency lock verification,
and measured Apple Silicon performance baselines.

## Test Pyramid

| Layer | Scope | Runtime | Required for |
|-------|-------|---------|--------------|
| Unit | Prompts, history, sentence splitter, text cleaning, WAV checks, VAD math | Seconds | Every pure-logic change |
| Adapter contract | FFmpeg, Parakeet, Ollama, Chatterbox against fakes or mocked transports | Seconds | Provider changes |
| WebSocket integration | `/ws/turn` with fake ports and real ASGI stack | Seconds | Any route/orchestration change |
| Browser | WAV encoder, VAD state machine, transport, cancellation, playback scheduling | Fast and deterministic | Frontend module changes |
| Hardware smoke | Real Parakeet, Ollama, Chatterbox, microphone, speakers | Manual/Apple Silicon | Before releases |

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

### History And Configuration

- History is capped at the last six messages or a stricter validated limit.
- Only allowed message roles and string content cross the boundary.
- Invalid JSON, missing config, malformed suffix, and oversized audio are
  rejected deterministically.
- Custom system prompt behavior remains compatible with the current client.

### Audio And TTS Text

- A 16 kHz mono PCM16 WAV skips FFmpeg.
- Non-16 kHz or non-WAV input uses the FFmpeg adapter.
- Markdown, URLs, emojis, repeated punctuation, and non-TTS prefixes are
  normalized as currently intended.
- Sentence splitting flushes on punctuation and final input boundaries.
- Vietnamese explanation lines stay visible but are excluded from English TTS.

### Cancellation And Barge-In

- Client stop-audio closes the active turn and stops scheduled playback.
- Barge-in invalidates the old turn before sending the new turn.
- Late events from an older turn are ignored by the browser.
- WebSocket disconnect stops LLM streaming, TTS generation, workers, and queues.
- A failed provider cannot leave `tts_audio_queue.get` or worker shutdown hung.

### Browser Compatibility

- AudioContext is unlocked from the microphone user gesture on Safari.
- The same unlocked context is reused across streamed replies.
- Visibility loss discards partial VAD audio and does not submit it.
- AudioWorklet fallback to ScriptProcessor still captures frames.
- Pause/resume and session teardown release media tracks and nodes.

## Test Design

- Define fakes for all provider ports after Priority 2.
- Use FastAPI/Starlette `TestClient.websocket_connect` for protocol tests.
- Use `httpx.MockTransport` for Ollama NDJSON streaming and failure tests.
- Generate short deterministic WAV data in fixtures instead of committing
  private speech.
- Export pure browser VAD/WAV helpers as ES modules for Node tests.
- Use Playwright or the Codex browser tooling only for browser integration; use
  unit tests for deterministic state-machine cases.
- Keep a separate opt-in hardware marker/suite for real MLX providers.

## Tooling

- Python: `pytest`, FastAPI test client, and `httpx.MockTransport`.
- Browser: Node's built-in test runner for pure modules; Playwright remains the
  next step for Safari-like audio lifecycle coverage.
- Coverage: prioritize domain/application boundaries, not a project-wide
  percentage that encourages model-loading tests.

## Commands

```bash
python -m pytest -q
python -m pytest tests/unit/test_speech_text.py
python -m pytest tests/contract/test_ollama_adapter.py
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

Record on the reference Apple Silicon machine:

- model load/warmup duration;
- transcript event delay after audio frame;
- first assistant text delay;
- first PCM chunk delay;
- barge-in to audio stop delay;
- idle and active memory;
- successful session on Chrome and iOS Safari with the selected voice file.

After each streaming refactor, compare against that baseline. A structural
refactor should not intentionally change latency, VAD thresholds, sentence
chunking, or playback timing.
