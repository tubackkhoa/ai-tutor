# DORA - Bilingual Local AI Companion

DORA is a FastAPI companion for text, voice, camera, and Live Vision. English
and Vietnamese speech recognition and synthesis run locally through Pipecat.
DeepSeek Flash is the only text and image model.

## Runtime

```text
Browser microphone
  -> browser VAD + 16 kHz PCM16 WAV
  -> Pipecat WhisperSTTService
     -> multilingual Faster Whisper large-v3, float32
  -> DORA behavior, visual intent, memory, and conversation orchestration
  -> DeepSeek Flash text or image completion
  -> sentence splitter
  -> Pipecat PiperTTSService
     -> English: en_US-lessac-high
     -> Vietnamese: vi_VN-vais1000-medium
  -> 22.05 kHz PCM16 WebSocket chunks
  -> scheduled browser playback
```

The existing `/ws/turn` contract is preserved: one JSON configuration frame,
optional binary audio, then `transcript`, `text_delta`, `tts_start`, binary PCM,
`text_done`, and `tts_done`.

## Requirements

- Python 3.10-3.12
- Ubuntu 22.04+ ARM64 for the intended Cortex-A53 deployment
- Chromium for the browser and kiosk interface
- A DeepSeek API key for text and vision
- About 3.1 GB of local speech model storage

The default is the full multilingual `large-v3` Whisper model with `float32`
CPU computation. It was selected for accuracy rather than edge-device fit: the
reference run used about 7.1 GB peak RSS and 11.2 seconds to transcribe a
3.4-second clip. A 2 GB Cortex-A53 cannot run this profile. Use
`int8_float32` for a smaller/faster high-quality profile, or the multilingual
Base model only when the device requires it.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python scripts/setup_edge_models.py
```

`setup_edge_models.py` downloads:

- `Systran/faster-whisper-large-v3`
- `en_US-lessac-high`
- `vi_VN-vais1000-medium`

Edit `.env` and set `DEEPSEEK_API_KEY`; never commit the real key.

## Configuration

```dotenv
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_THINKING_MODE=disabled

COMPANION_LANGUAGE=auto
STT_MODEL=models/faster-whisper/large-v3
STT_COMPUTE_TYPE=float32
STT_LANGUAGE=auto

TTS_VOICE_EN=models/piper/en_US-lessac-high.onnx
TTS_VOICE_VI=models/piper/vi_VN-vais1000-medium.onnx
```

`COMPANION_LANGUAGE=auto` keeps English as the fallback for ambiguous short
utterances while allowing every turn to follow the user's detected dominant
language. `STT_LANGUAGE` accepts `auto`, `en`, or `vi`.

`AUDIO_INPUT_MODE` was not a real setting in this application. Audio is still
captured and segmented by the browser VAD before being sent to the local STT
model. Server-side model VAD/full-duplex audio requires a separate protocol
migration.

Both Piper voices must use the same sample rate because one `/ws/turn` response
advertises one PCM rate. The English high voice and Vietnamese medium voice
both use 22.05 kHz. Vietnamese `vais1000-medium` is the highest-quality voice
available in the official Piper voice set.

## Run

```bash
source .venv/bin/activate
python -m uvicorn app:app \
  --host 127.0.0.1 \
  --port 8000 \
  --workers 1 \
  --limit-concurrency 2
```

Open `http://127.0.0.1:8000`.

## Behavior

- The browser runs continuous VAD and automatically submits one turn after
  trailing silence.
- English and Vietnamese turns can be mixed in one conversation. The companion
  responds in the user's current dominant language.
- Each completed sentence starts local TTS before the full text response ends.
- The correct Piper voice is selected per sentence.
- Stop-audio, barge-in, WebSocket disconnect, and task cancellation stop
  upstream generation and downstream playback work.
- Camera Off, Camera Ready, Live Vision, uploaded images, multi-image context,
  visual-intent requests, and client-session-only frame expiry remain enabled.
- SQLite long-term memory supports local retrieval, deduplication, expiry,
  edit/delete controls, and sensitive-data rejection.
- No image is persisted by the memory repository.

## DeepSeek Boundary

Only `deepseek-flash` is accepted. The OpenAI-compatible adapter remains only
as the HTTP/SSE implementation used to talk to DeepSeek; Ollama and alternate
text/vision provider selection have been removed.

The adapter consumes standard `choices[].delta.content` chunks and never sends
reasoning-only fields to the browser or TTS.

## Verification

Fast deterministic suite:

```bash
python -m pytest -q
node --test tests/browser/*.test.js
```

Local STT smoke test with a 16 kHz mono PCM16 WAV:

```bash
python scripts/check_stt.py /tmp/speech.wav
```

The suite uses fake providers and never downloads a model or calls DeepSeek.
The real local check transcribed both English and Vietnamese generated clips
with `faster-whisper-large-v3` and synthesized the English high and Vietnamese
medium Piper voices at 22.05 kHz. `large-v3` fixed the Vietnamese `DORA` name
error produced by smaller models.

Before release, run the camera, microphone, speaker, barge-in, and kiosk tests
on the target Cortex-A53. Record first-transcript, first-text, first-audio,
barge-in-stop latency, and peak RSS.

## Project Layout

```text
tutor/
├── api/          FastAPI and WebSocket adapters
├── application/  turn, behavior, vision, memory, and conversation orchestration
├── adapters/     Pipecat Whisper/Piper, DeepSeek SSE, PyAV, SQLite
├── contracts/    validated HTTP and WebSocket schemas
├── domain/       prompts, language detection, behavior, history, speech text
├── ports/        provider-neutral interfaces
└── runtime/      one composition root and model lifecycle
static/
├── css/
└── js/           audio, camera, transport, memory, state, and rendering modules
tests/
├── unit/
├── contract/
├── integration/
└── browser/
```

See [architecture](docs/architecture.md),
[Ubuntu edge deployment](docs/ubuntu-cortex-a53-edge.md), and
[testing strategy](docs/testing-strategy.md) for the detailed contracts.
