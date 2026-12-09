# Ubuntu ARM64 / Cortex-A53 Edge Deployment

Status: target deployment profile, 2026-12-09

## Target Hardware

- CPU: quad-core ARM Cortex-A53, 64-bit
- RAM: 2 GB DDR3
- Storage: 32 GB SSD
- Display: 1024 x 600 capacitive touch screen
- Main camera: 5 MP
- Audio: one microphone input and one 3 W speaker
- OS: Ubuntu ARM64
- Browser: Chromium/kiosk mode

## Architecture Decision

The device runs these components locally:

- FastAPI and one Uvicorn worker;
- Chromium with the browser VAD and WebSocket client;
- Sherpa-ONNX Moonshine Tiny INT8 for speech recognition;
- faster-whisper Base INT8 as an explicit fallback;
- OpenVINO Whisper as an optional benchmark/runtime alternative;
- Piper ONNX for English speech synthesis;
- optional Sherpa-ONNX Pocket TTS for English cloned speech;
- SQLite for long-term memory;
- PyAV/libav for in-process browser-audio fallback normalization;
- PyAV for voice-reference preparation.

Reasoning and vision run through a remote or LAN OpenAI-compatible service.
A local 3B vision model and a local multi-billion-parameter chat model are not
viable on 2 GB RAM.

## Memory Budget

Approximate steady-state targets:

| Component | Target memory |
|-----------|---------------|
| Ubuntu and services | 350-500 MB |
| Chromium kiosk | 300-500 MB |
| Python API | 100-180 MB |
| Sherpa-ONNX Moonshine Tiny INT8 | 220-300 MB |
| Piper voice | 50-120 MB |
| Sherpa Pocket cloned TTS (replaces Piper) | 630-750 MB |
| SQLite and buffers | 20-80 MB |

Run only one Uvicorn worker. Live Vision defaults to a 15-second interval to
avoid sustained CPU and network load.

## Models

Default speech recognition:

```text
sherpa-onnx-moonshine-tiny-en-int8
```

Configuration:

```dotenv
STT_ENGINE=sherpa_onnx
STT_MODEL=models/sherpa-onnx/moonshine-tiny-en-int8
STT_CPU_THREADS=3
```

Faster-whisper remains available as a compatibility fallback:

```dotenv
STT_ENGINE=faster_whisper
STT_MODEL=models/faster-whisper/base
```

Optional OpenVINO benchmark model:

```text
OpenVINO/whisper-base-int8-ov
```

Sherpa-ONNX Moonshine is the default because the same short phrase remained
exact through a 5 dB SNR noise sweep, its development-host peak RSS was about
260-300 MB versus about 450-470 MB for faster-whisper Base, and decode time was
about 0.02-0.03 seconds versus 0.28-0.32 seconds on the same short fixture.
It also produced the complete transcript on a 16.7-second fixture where the
tested faster-whisper path truncated the final clause. The target Cortex-A53
still needs its own final smoke benchmark; if ARM64 timing differs, switching
back requires only the two `STT_*` environment variables above.

For OpenVINO benchmarking:

```dotenv
STT_ENGINE=openvino
STT_MODEL=OpenVINO/whisper-base-int8-ov
OPENVINO_MODEL_DIR=models/openvino/whisper-base-int8-ov
```

The companion is English-only:

```dotenv
COMPANION_LANGUAGE=en
STT_LANGUAGE=en
STT_FALLBACK_LANGUAGE=en
```

This prevents auto-detection from routing Vietnamese speech to Chinese and
prevents the English Piper voice from speaking Vietnamese output.

Whisper decoder loops are bounded with greedy temperature, a repetition
penalty, `no_repeat_ngram_size=3`, and `STT_MAX_NEW_TOKENS=96`. Transcript
normalization also collapses repeated punctuation and repeated words before
the text enters conversation memory or the LLM request.

Speech synthesis:

```text
en_US-lessac-medium
vi_VN-vais1000-medium
```

Piper loads only the active language model and releases the previous model
when switching languages.

Cloned TTS is not part of the base memory budget. Pocket TTS measured
630-750 MB peak RSS on the development host, so it can approach the 2 GB limit
when Chromium, Moonshine, and the OS are active. Use a prepared reference:

```bash
python scripts/prepare_voice_reference.py
```

```dotenv
TTS_ENGINE=sherpa_pocket
TTS_CPU_THREADS=2
TTS_NUM_STEPS=5
TTS_MAX_REFERENCE_SECONDS=10
TTS_SHERPA_MODEL=models/sherpa-onnx/pocket-tts-int8-2026-01-26
VOICE_AUDIO=voice/reference-clone.wav
```

`auto` and `piper` use the text-faithful Piper voice. Pocket cloning requires
`TTS_ENGINE=sherpa_pocket`. Reference preparation keeps 250 ms before the first
voiced frame; removing that guard can make Pocket drop or substitute words.
Pocket generation also applies deterministic seed retries and rejects runaway
audio before emitting PCM.

The legacy Chatterbox adapter remains explicit-only. The installed
Chatterbox/librosa/Numba stack failed real clone warmup with
`no locator available`; it is not selected by `auto`.

## Install

```bash
cd /opt/dora/ai_tutor
./deploy/install-ubuntu-arm64.sh
```

Edit `.env` and provide the remote LLM/Vision endpoint and API key. Then:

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

For kiosk mode:

```bash
./deploy/run-kiosk.sh
```

The included systemd unit assumes `/opt/dora/ai_tutor` and a `dora` service
account.

## Camera And Screen

The 5 MP camera stream is reduced in the browser:

- Camera Ready: longest edge 960 px;
- Live Vision: longest edge 768 px;
- uploaded source image: longest edge 1280 px;
- output attachment: JPEG, at most 4 MB.

The UI includes a compact layout for 1024 x 600 screens. The screen and touch
input are provided by Chromium; the application does not access framebuffer
devices directly.

## Hardware Not Controlled By This Application

The current codebase controls camera, microphone, speaker, UI, and compute
providers. It does not expose a motor, light, battery, charging-state, fall
detection, or obstacle-avoidance driver. Those require a board-specific GPIO,
I2C, UART, or MCU adapter and should not be simulated.

## Validation On Target Hardware

1. Confirm `python -c "import sherpa_onnx"` succeeds for the default engine.
   When benchmarking OpenVINO instead, confirm `openvino_genai` imports.
2. Run a five-second 16 kHz English WAV through the selected STT engine:

```bash
python scripts/check_stt.py /tmp/stt.wav
```

The 16 kHz WAV is passed directly to the selected STT adapter as a waveform.
The script reports model load time, inference time, and process peak RSS so the
result can be compared with the benchmark record.
For faster-whisper this avoids its internal
`av.open(..., metadata_errors=...)` path.

3. Confirm first Piper PCM chunk and sample rate.
4. Open Chromium at 1024 x 600 and verify no clipped primary controls.
5. Verify camera/microphone permission and immediate off controls.
6. Measure CPU, RAM, first transcript, and first audio latency.
7. Verify remote-provider failure returns a typed error without hanging.

If the backend starts but speech recognition fails, check:

```bash
curl -s http://127.0.0.1:8000/api/health | python -m json.tool
```

`stt_available` must be `true` and `stt_error` must be `null`. OpenVINO/Piper
warm-up failures no longer stop the web UI from starting, so this endpoint
remains available for diagnosis.
