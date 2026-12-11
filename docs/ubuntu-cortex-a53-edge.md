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
- Pipecat `WhisperSTTService` with multilingual Faster Whisper large-v3;
- Pipecat `PiperTTSService` with cached English and Vietnamese voices;
- PyAV/libav for non-contract audio normalization;
- SQLite long-term memory.

Remote:

- DeepSeek Flash for text and image reasoning.

The device does not run a local reasoning or vision model.

## Speech Models

Default recognition model:

```text
Systran/faster-whisper-large-v3
models/faster-whisper/large-v3
```

Configuration:

```dotenv
STT_MODEL=models/faster-whisper/large-v3
STT_COMPUTE_TYPE=float32
STT_LANGUAGE=auto
```

This is multilingual and supports both English and Vietnamese. English-only
`.en` models must not be used for the bilingual build.

The full `large-v3` model with `float32` is the accuracy-first reference
profile, not an edge profile. The reference Mac used about 7.1 GB peak RSS and
11.2 seconds for a 3.4-second clip. A 2 GB Cortex-A53 cannot run it.

For a practical high-quality device profile, use:

```dotenv
STT_COMPUTE_TYPE=int8_float32
```

This used about 3.5 GB RSS on the reference machine. If the device still cannot
sustain memory and latency, download and benchmark the multilingual Base model:

```bash
hf download Systran/faster-whisper-base \
  --local-dir models/faster-whisper/base
```

Then set:

```dotenv
STT_MODEL=models/faster-whisper/base
```

Keep `STT_LANGUAGE=auto`; provider selection and application code do not change.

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
| multilingual Whisper large-v3 float32 | about 7 GB reference |
| large-v3 int8_float32 | about 3.5 GB reference |
| English high + Vietnamese medium Piper | 120-220 MB |
| SQLite and buffers | 20-80 MB |

The accuracy-first profile is not viable on 2 GB hardware. Use
`int8_float32`, then multilingual Base, according to measured memory and
latency. Run one Uvicorn worker and keep Live Vision off when memory is tight.

## Language Policy

```dotenv
COMPANION_LANGUAGE=auto
STT_LANGUAGE=auto
```

The model detects speech language per turn. DORA mirrors the dominant language
of the user's text in English or Vietnamese. `COMPANION_LANGUAGE=en` or `vi`
changes only the fallback for ambiguous input, not the languages accepted.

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
