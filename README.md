# DORA - A Voice Companion With A Face

DORA is a robot companion in Python. She listens, thinks, speaks, and draws her own
face straight to the screen, without a web browser. For now the robot is a Mac; the
same program is meant to move to a Linux board later. A phone on the same Wi-Fi is
the remote control.

```text
robot/    the robot: python robot/app.py
  body/     face, microphone, loudspeaker, paired phones
  tutor/    the mind: speech, memory, safety, conversation
mobile/   the control page for the phone (plain HTML, works in a WebView)
docs/     architecture and decisions
```

`.env`, `models/` and `data/` stay beside these folders and are never committed.

## Install

Python 3.10-3.12, about 500 MB for the speech models, and a DeepSeek API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r robot/requirements.txt      # Linux also: apt install libportaudio2
cp .env.example .env                       # then set DEEPSEEK_API_KEY
python robot/scripts/setup_edge_models.py
```

Missing speech models are also downloaded at the first start
(`MODEL_AUTO_DOWNLOAD=true`).

## Run

```bash
.venv/bin/python robot/app.py              # --fullscreen, --port 8080
```

1. DORA sleeps while the models load, then opens her eyes and shows a QR code.
2. Scan it with a phone on the same Wi-Fi, or open the address below it and type the
   six digits. macOS may ask to let Python accept incoming connections: allow it.
3. Tap the microphone on the phone, or press `M` on the robot. macOS asks for the
   microphone once. It is never opened by itself.

| Key | |
|---|---|
| `M` | microphone on / off |
| `Space` | stop talking |
| `P` | show / hide the pairing code |
| `F`, `Esc` | full screen, leave it |
| `Cmd+Q`, `Ctrl+Q` | quit |

Speak over DORA to interrupt her: she lowers her voice, then stops and listens. "Thôi"
or "dừng lại" just stops her. After a noise or a short "ừ" she goes on where she was.

On the phone: microphone, stop, volume, typed messages, faces, the owner's voice
samples, memories (add, edit, delete), and paired phones.

## Known Limits

- Interrupting DORA by voice works from her fourth second of speech on: until then she
  is learning how her own voice sounds in the room. It has been tested in simulated
  rooms only. If she keeps interrupting herself, turn the volume down or set
  `VOICE_INTERRUPT=false`.
- There is no camera yet. Asked to look at something, she says so.
- After changing headphones or loudspeakers, restart the program.
- The phone talks to the robot over plain HTTP, so use a Wi-Fi network you trust.

## Speech

By default DORA hears Vietnamese only (`SPOKEN_LANGUAGES=vi`): Gipformer 1.5 68M
INT8, with no language detection. `SPOKEN_LANGUAGES=en,vi` adds Whisper Tiny
language ID and an English model. All settings are explained in `.env.example`.

### Default Voice: Chotu-TTS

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

### Optional cloned voice

```bash
pip install -r robot/requirements-voice-clone.txt
python robot/scripts/enroll_voice.py data/my_voice.wav --consent \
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

## Memory, Owner And Safety

- Long-term memory is a local SQLite file. Everything in it can be read, edited and
  deleted on the phone; sensitive data is refused.
- Once the owner's voice is enrolled, DORA answers only the owner
  (`OWNER_ONLY=false`: everyone, but private memories stay private). Only embeddings
  are stored, never recordings.
- Every turn passes a child-safety flow before the model is asked.

Text goes to DeepSeek for replies. Speech recognition, the voice, memory and owner
recognition run on the robot; sound never leaves it.

## Tests

```bash
cd robot && ../.venv/bin/python -m pytest -q
node --check mobile/app.js
```

The tests use fakes: no model, key, microphone or window is needed.

More: [architecture](docs/architecture.md), [testing](docs/testing-strategy.md),
[running on an ARM board](docs/ubuntu-cortex-a53-edge.md).
