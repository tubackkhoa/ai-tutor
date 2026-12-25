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
- Whisper Tiny language identification and English Faster Whisper Base, only with
  `SPOKEN_LANGUAGES=en,vi` (the default is `vi`);
- owner recognition: CAM++ voice, YuNet/SFace faces, loaded once enrolled;
- Vietnamese Gipformer 1.5 68M INT8 through sherpa-onnx;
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
gipformer1.5-68M-rnnt int8        -> Vietnamese STT
```

Configuration:

```dotenv
LID_MODEL=models/faster-whisper/tiny
LID_COMPUTE_TYPE=int8
LID_MIN_CONFIDENCE=0.55
STT_ENGINE_EN=pipecat_whisper
STT_ENGINE_VI=sherpa_zipformer
STT_MODEL_EN=models/faster-whisper/base.en
STT_MODEL_VI=models/sherpa-onnx/gipformer1.5-68M-rnnt-int8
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

English Base is fast for English. The Vietnamese model is Gipformer 1.5, a
68M-parameter Zipformer transducer (about 78 MB of INT8 weights, MIT license),
pinned to a fixed Hugging Face revision in `scripts/setup_edge_models.py`. Only
the language actually spoken is loaded into RAM, and both STT models stay cached
after first use.

Gipformer replaced the 30M Sherpa Zipformer (`hynt/Zipformer-30M-RNNT-6000h`)
after a desk-robot evaluation on 199 GigaSpeech2 Vietnamese conversational test
clips (6,854 words) with simulated noise:

| Condition | 30M WER | Gipformer 1.5 WER |
|-----------|---------|-------------------|
| Clean conversational | 9.25% | 7.46% |
| Fan/motor hum, 10 dB SNR | 10.72% | 8.54% |
| Household events, 5 dB SNR | 10.85% | 9.05% |
| Background speech, 10 dB SNR | 11.31% | 10.04% |
| Background speech, 5 dB SNR | 17.51% | 18.35% |
| Far-field reverb + noise | 21.87% | 19.75% |

On a development Mac it decoded about 20% slower and used about 100 MB more
peak RSS than the 30M model. Cortex-A53 latency still needs measuring; loud
competing speech is the remaining weak spot and is better handled by turn
gating and microphone placement than by the STT model.

To compare against the previous model or another Vietnamese Sherpa transducer,
fetch it (`python scripts/setup_edge_models.py --with-legacy-vi-30m`), record
device-microphone clips with reference transcripts, then on the A53 run:

```bash
python scripts/compare_vi_stt.py recordings/vi.tsv \
  --model gipformer=models/sherpa-onnx/gipformer1.5-68M-rnnt-int8 \
  --model legacy30m=models/sherpa-onnx/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09 \
  --threads 2 --max-p95-ms <budget> --details /tmp/vi-details.tsv
```

The first `--model` is the baseline. The script reports `SWITCH` only for at
least a 10% relative WER reduction with p95 decode latency inside the budget.
To roll back, set `STT_MODEL_VI` to the legacy 30M directory.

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
| Vietnamese Gipformer 1.5 INT8 | 200-300 MB |
| English high + Vietnamese medium Piper | 120-220 MB |
| SQLite and buffers | 20-80 MB |
| LangGraph child-safety flow | 40-60 MB |
| Optional cloned voice, VieNeu v3 Nano | 400-500 MB |

Run one Uvicorn worker and keep Live Vision off when memory is tight.

The cloned voice is optional and not in the default budget. On the 2 GB device
enroll with `--model v3nano` (the Turbo default, 1.1-1.4 GB, does not fit);
`TTS_CLONE_LANGUAGES=auto` then keeps English on Piper. Use
`TTS_CLONE_STEPS=8` if replies start too slowly, and measure first audio and
peak RSS before enabling it for children. Enroll on a desktop
(`scripts/enroll_voice.py`) and copy only `data/voice/clone_profile.json` to
the device.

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
