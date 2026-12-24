# DORA - Bilingual Local AI Companion

DORA is a FastAPI companion for text, voice, camera, and Live Vision. English
and Vietnamese speech recognition and synthesis run locally through Pipecat.
DeepSeek Flash is the only text and image model.

## Runtime

```text
Browser microphone
  -> browser VAD + 16 kHz PCM16 WAV
  -> Gipformer 1.5 68M INT8 (Sherpa Zipformer), Vietnamese
     (SPOKEN_LANGUAGES=en,vi adds Whisper Tiny language ID + an English model)
  -> noise level and owner recognition, as context for the reply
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
- About 500 MB of local speech model storage

By default DORA listens for Vietnamese only (`SPOKEN_LANGUAGES=vi`), which skips
language ID and saves over a second per spoken turn on a small server. With
`SPOKEN_LANGUAGES=en,vi` a local language-ID model runs first. English then uses the
faster English-only Base model; Vietnamese uses the Gipformer 1.5 68M INT8
Zipformer transducer. Each STT model loads lazily, so only languages actually used
occupy RAM. On a desktop or a board with 4 GB or more, NVIDIA Parakeet TDT
0.6B v3 makes about 3x fewer English errors (`setup_edge_models.py
--with-parakeet`, `STT_ENGINE_EN=sherpa_parakeet`; see `.env.example`).

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python scripts/setup_edge_models.py
```

On a 4 GB RAM / 2 vCPU server, start from `.env.example.small` instead
(`cp .env.example.small .env`). It uses Parakeet for English, Gipformer for
Vietnamese and the VieNeu Nano cloned voice (Vietnamese only), and preloads
STT at startup. It needs `python scripts/setup_edge_models.py --with-parakeet`
and `pip install -r requirements-voice-clone.txt`.

The server also downloads any missing LID, STT, or Piper model into `models/`
when it starts (`MODEL_AUTO_DOWNLOAD=true`, the default), using the path in
`.env` to find its source: `faster-whisper/<name>` from Hugging Face
`Systran/faster-whisper-<name>`, the pinned Gipformer repo,
`sherpa-onnx/sherpa-onnx-*` from the sherpa-onnx `asr-models` release, and
`piper/<voice>.onnx` from the Piper voice list. The first start waits for the
download; a failed download is logged and the model is reported missing as
before. Set `MODEL_AUTO_DOWNLOAD=false` on offline devices.

`setup_edge_models.py` downloads:

- `Systran/faster-whisper-tiny`
- `Systran/faster-whisper-base.en`
- `g-group-ai-lab/gipformer1.5-68M-rnnt` INT8 (Vietnamese, via sherpa-onnx)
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
SPOKEN_LANGUAGES=vi
COMPANION_TIMEZONE=Asia/Ho_Chi_Minh
OWNER_RECOGNITION=true
OWNER_ONLY=true
SPEAK_FIRST=true

LID_MODEL=models/faster-whisper/tiny
LID_COMPUTE_TYPE=int8
LID_MIN_CONFIDENCE=0.55

STT_ENGINE_EN=pipecat_whisper
STT_ENGINE_VI=sherpa_zipformer
STT_MODEL_EN=models/faster-whisper/base.en
STT_MODEL_VI=models/sherpa-onnx/gipformer1.5-68M-rnnt-int8
STT_COMPUTE_TYPE=int8
SHERPA_NUM_THREADS=2

TTS_VOICE_EN=models/piper/en_US-lessac-high.onnx
TTS_VOICE_VI=models/piper/vi_VN-vais1000-medium.onnx
```

Whisper Tiny scores 99 languages, but only English and Vietnamese are compared:
Vietnamese evidence also includes the tonal/East Asian labels Tiny confuses it
with on short clips (`zh`, `th`, `km`, `ja`, `ko`, ...). `LID_MIN_CONFIDENCE` is the
winner's share of that en/vi evidence. Below it, or with no en/vi evidence at
all, the turn goes to the `COMPANION_LANGUAGE` engine (English for `auto`)
instead of being dropped; English Whisper's no-speech filter still turns noise
into `empty_transcript`, with no DeepSeek call.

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


## Default Voice: Chotu-TTS

DORA speaks with Chotu-TTS (`TTS_ENGINE=chotu`): a ~1 MB ONNX voice that reads
Vietnamese with English words in one voice, about 140x faster than real time on
one CPU core and ~100 MB of RAM. Put the files exported by the Chotu-TTS
Vietnamese fork in `models/chotu/`:

```text
models/chotu/chotu_vi_int8.onnx   # streaming graph (int8)
models/chotu/vocab.json           # its phoneme vocabulary
models/chotu/vn_clone.bin         # voice vector (vn_* Northern, vs_* Southern)
```

Without them, Piper speaks. English-only sentences are less clear than Piper's
(about 11% vs 1% word errors); `TTS_CHOTU_LANGUAGES=vi` keeps English on Piper.
## Behavior

- The browser runs continuous VAD and automatically submits one turn after
  trailing silence.
- With `SPOKEN_LANGUAGES=en,vi`, English and Vietnamese speech can be mixed. The companion
  responds in the user's current dominant language.
- Each completed sentence starts local TTS before the full text response ends.
- The correct Piper voice is selected per sentence.
- Stop-audio, barge-in, WebSocket disconnect, and task cancellation stop
  upstream generation and downstream playback work.
- Camera Off, Camera Ready, Live Vision, uploaded images, multi-image context,
  visual-intent requests, and client-session-only frame expiry remain enabled.
- SQLite long-term memory supports local retrieval, deduplication, expiry,
  edit/delete controls, and sensitive-data rejection. It remembers where things
  are and dated events ("nhớ giúp mình..."), and replaces facts that changed.
- The "Nhận diện chủ nhân" panel enrolls the owner's voice and face. Once
  a voice is enrolled DORA ignores speech from anyone else (`OWNER_ONLY=false`:
  it answers everyone but keeps the owner's memories private). Only
  embeddings are stored, and one button deletes them.
- In Live Vision DORA notices when the enrolled owner laughs or cries and asks
  about it herself (`SPEAK_FIRST=false` turns this off).
- In a noisy room DORA says so in conversation and suggests a fix.
- No image is persisted by the memory repository.
- A LangGraph child-safety flow checks every turn. A child who may be hurt or
  in danger gets a fixed, warm reply that points to a trusted adult and a free
  helpline; topics that are not for children get a gentle redirect to another
  activity; sad, bullied, or risky moments get extra guidance for the model.
  See `docs/architecture.md`.

### Optional cloned voice

```bash
pip install -r requirements-voice-clone.txt
python scripts/enroll_voice.py data/my_voice.wav --consent \
  --segments 0-6.4,14.1-16.1 --preview "Xin chào! Hello, I'm DORA."
```

Give 8-10 s of one person speaking. `--segments` keeps only the parts where
that person talks (leave out other voices and noises); pauses and clipped audio
are cut automatically. The denoiser is off by default because it also strips
the voice's character; add `--denoise` only for a noisy recording. The clone
copies the speaker's pace: for a slow speaker add `--tempo 1.3` (higher makes
words unclear).

Then set `TTS_ENGINE=vieneu_clone` in `.env`. Enrollment writes only a voice
profile (`data/voice/clone_profile.json`), not the recording. Only clone a voice
whose owner agreed (a parent for a child's voice). The default VieNeu-TTS v3
Turbo profile is the clearest clone in both English and Vietnamese and needs a
board with 4 GB of RAM. On a 2 GB board enroll with `--model v3nano`: it speaks
Vietnamese only, and English stays on Piper (`TTS_CLONE_LANGUAGES=auto`).

Turbo profiles (`--model v3turbo`) load their ONNX weights from separate
`.data` files. onnxruntime older than 1.32 rejects these when they come
straight from the Hugging Face cache, so the adapter then hard-links the files
into `~/.cache/huggingface/dora-colocated/` and loads them from there. Run the
app from the project `.venv` so it uses the dependencies installed here.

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
through the Tiny LID router. English used `base.en`; Vietnamese used the then-default
30M Sherpa Zipformer. Both Piper voices synthesized at 22.05 kHz. First routed-turn
latency was about 0.81 seconds for English and 0.59 seconds for Vietnamese.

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
