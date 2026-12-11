# Ubuntu ARM64 / Cortex-A53 Edge Deployment

Status: Pipecat bilingual profile, 2026-12-11

## Target Hardware

- CPU: quad-core ARM Cortex-A53, 64-bit
- RAM: 2 GB DDR3
- Storage: 32 GB SSD
- Display: 1024 x 600 capacitive touch screen
- Main camera: 5 MP
- Audio: one microphone input and one 3 W speaker
- OS: Ubuntu ARM64
- Browser: Chromium/kiosk mode

## Runtime Components

Local:

- FastAPI and one Uvicorn worker;
- Chromium browser VAD, microphone capture, and PCM playback;
- Whisper Tiny language identification;
- English Faster Whisper Base through Pipecat;
- Vietnamese Sherpa Zipformer 30M INT8;
- Pipecat `PiperTTSService` with cached English and Vietnamese voices;
- PyAV/libav for non-contract audio normalization;
- SQLite long-term memory.

Remote:

- DeepSeek Flash for text and image reasoning.

The device does not run a local reasoning or vision model.

## Speech Models

Default routed speech stack:

```text
Systran/faster-whisper-tiny       -> language identification
Systran/faster-whisper-base.en    -> English STT
sherpa zipformer vi 30M int8      -> Vietnamese STT
```

Configuration:

```dotenv
LID_MODEL=models/faster-whisper/tiny
LID_COMPUTE_TYPE=int8
LID_MIN_CONFIDENCE=0.55
STT_ENGINE_EN=pipecat_whisper
STT_ENGINE_VI=sherpa_zipformer
STT_MODEL_EN=models/faster-whisper/base.en
STT_MODEL_VI=models/sherpa-onnx/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09
STT_COMPUTE_TYPE=int8
SHERPA_NUM_THREADS=2
```

Whisper Tiny scores 99 languages, but only English and Vietnamese are compared:
Vietnamese evidence also includes the tonal/East Asian labels Tiny confuses it
with on short clips (`zh`, `th`, `km`, `ja`, `ko`, ...). `LID_MIN_CONFIDENCE` is the
winner's share of that en/vi evidence. Below it, or with no en/vi evidence at
all, the turn goes to the `COMPANION_LANGUAGE` engine (English for `auto`)
instead of being dropped; English Whisper's no-speech filter still turns noise
into `empty_transcript`, with no DeepSeek call.

English Base is fast for English. The Vietnamese Zipformer model is only about
32 MB of weights and is specialized for Vietnamese. Only the language actually
spoken is loaded into RAM, and both STT models stay cached after first use.

To switch Vietnamese back to Faster Whisper for comparison:

```bash
hf download Systran/faster-whisper-small \
  --local-dir models/faster-whisper/small
```

Then set:

```dotenv
STT_ENGINE_VI=pipecat_whisper
STT_MODEL_VI=models/faster-whisper/small
```

## Voices

```dotenv
TTS_VOICE_EN=models/piper/en_US-lessac-high.onnx
TTS_VOICE_VI=models/piper/vi_VN-vais1000-medium.onnx
```

The English high and Vietnamese medium voices both use 22.05 kHz. The adapter
rejects mismatched voice
sample rates because the WebSocket response advertises one rate for all chunks.

The Pipecat adapter loads each voice lazily and caches both services. Warmup
loads both local voices so `/api/health` can report voice failures at startup.

## Approximate Memory Budget

Exact Cortex-A53 use must be measured. Reference targets:

| Component | Target |
|-----------|--------|
| Ubuntu and services | 350-500 MB |
| Chromium kiosk | 300-500 MB |
| Python API | 120-220 MB |
| Whisper Tiny LID | 80-160 MB |
| English Base | 300-500 MB |
| Vietnamese Sherpa Zipformer INT8 | 100-200 MB |
| English high + Vietnamese medium Piper | 120-220 MB |
| SQLite and buffers | 20-80 MB |

Run one Uvicorn worker and keep Live Vision off when memory is tight.

## Language Policy

```dotenv
COMPANION_LANGUAGE=auto
LID_MIN_CONFIDENCE=0.55
```

Tiny Whisper detects speech language per turn. DORA mirrors the dominant
language of the transcribed text in English or Vietnamese.
`COMPANION_LANGUAGE=en` or `vi` changes only the fallback for ambiguous text,
not the languages accepted by the router.

## DeepSeek Configuration

```dotenv
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_THINKING_MODE=disabled
```

Only `deepseek-flash` is accepted. The text and vision adapters share this
configuration. API keys must never be logged, returned, or committed.

## Install

```bash
cd /opt/dora/ai_tutor
./deploy/install-ubuntu-arm64.sh
```

Edit `.env` and provide the DeepSeek key. Then:

```bash
.venv/bin/python -m uvicorn app:app \
  --host 127.0.0.1 \
  --port 8000 \
  --workers 1 \
  --limit-concurrency 2
```

Open:

```text
http://127.0.0.1:8000
```

Kiosk:

```bash
./deploy/run-kiosk.sh
```

## Audio Contract

Browser microphone to server:

- 16 kHz;
- mono;
- little-endian PCM16;
- WAV container;
- 16 kHz path bypasses decode/resample.

Server to browser:

- `tts_start.sample_rate` before the first audio byte;
- raw little-endian PCM16;
- no WAV header after `tts_start`.

The browser schedules each chunk through Web Audio. Barge-in and stop-audio
invalidate the current socket and scheduled sources.

## Validation

1. Confirm the installed Pipecat services import:

```bash
python -c "from pipecat.services.whisper.stt import WhisperSTTService; \
from pipecat.services.piper.tts import PiperTTSService"
```

2. Run a five-second English WAV:

```bash
python scripts/check_stt.py /tmp/speech_en.wav
```

3. Run a Vietnamese WAV with the same model:

```bash
python scripts/check_stt.py /tmp/speech_vi.wav
```

The script reports load time, inference time, peak RSS, detected configuration,
and transcript. It uses the real Pipecat service.

4. Confirm Piper first chunk and sample rate for both languages.
5. Open Chromium at 1024 x 600 and check touch controls and audio unlock.
6. Verify microphone/camera permission and immediate off controls.
7. Verify stop-audio and barge-in.
8. Verify DeepSeek failures return a typed error without hanging the socket.

Check health:

```bash
curl -s http://127.0.0.1:8000/api/health | python -m json.tool
```

Required fields:

- `stt_available=true` and `stt_error=null`;
- `voice_files_present=true`;
- `llm_provider=deepseek`;
- `llm_model=deepseek-flash`.

## Release Measurements

Record:

- Whisper model load and warmup;
- English and Vietnamese transcript latency;
- first DeepSeek text delta;
- first Piper PCM chunk;
- barge-in to silence;
- idle and active RSS;
- successful microphone, camera, and speaker session in kiosk mode.
