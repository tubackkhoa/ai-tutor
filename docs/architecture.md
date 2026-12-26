# DORA Architecture

Status: robot without a browser, phone as remote control, 2026-12-26

## Summary

One Python process is the whole robot. `robot/body` draws the face, listens and
speaks; `robot/tutor` is the mind, a modular monolith with provider-neutral ports.
`mobile/` is a plain web page that a phone opens from the robot over the local
network. Text and image completion have one backend: DeepSeek Flash.

## Runtime Flow

```text
microphone (sounddevice, 16 kHz)          phone: typed text, orders, memories
  -> UtteranceCutter (Silero VAD)           -> PhoneGate -> /ws/control, /api/*
  -> Talk  <-------------------------------------'
  -> TurnService, called directly, no socket in between
       -> STT -> transcript gate -> owner and noise (scene)
       -> ChildSafetyFlow (LangGraph): support/redirect/guide/allow
       -> BehaviorOrchestrator -> memory -> DeepSeek stream -> sentence splitter
       -> TTS, sentence by sentence
  -> Talk
       -> Speaker: one queue of sound, with the text and faces pinned to it
       -> Director -> Face -> Screen -> Window (60 frames a second)
```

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
  SSE parsing, PyAV, SQLite, and memory embeddings.
- `runtime/providers.py` is the only concrete provider composition root.
- `domain` owns bilingual language detection, prompts, history rules, behavior
  contracts, and TTS-safe text.

Pipecat SDK objects and frames never cross into application or browser code.
The voice adapters expose only the existing `SpeechToText` and
`StreamingTextToSpeech` ports.

## Folder Structure

```text
robot/
├── app.py                 entry point: window on the main thread, the rest beside it
├── body/
│   ├── robot.py           builds the body around the mind
│   ├── talk.py            listen -> reply -> speak; history of the conversation
│   ├── state.py           what phones are told
│   ├── phones.py          pairing code and keys of paired phones
│   ├── api.py             PhoneGate, /api/pair, /api/expressions, /ws/control
│   ├── face/              pose, drawing, director, screen, window
│   └── audio/             microphone, voice_model, utterance, speaker
├── tutor/
│   ├── main.py, config.py
│   ├── api/               memory, identity, vision, health and /ws/turn routes
│   ├── application/       turn, memory, scene, behavior and vision orchestration
│   ├── orchestration/     child-safety flow, tool loop, workflows
│   ├── domain/            prompts, language, safety rules, speech text
│   ├── contracts/         validated HTTP and WebSocket schemas
│   ├── ports/             provider-neutral interfaces
│   ├── adapters/          STT, TTS, DeepSeek, MCP, SQLite, identity models
│   └── runtime/           the only concrete provider composition root
├── assets/                expressions.json, font, small models
├── scripts/
└── tests/{unit,contract,integration,body}/
mobile/                    index.html, style.css, app.js
```

Paths such as `application/scene.py` below are inside `robot/tutor/`. `body` may
import `tutor`; `tutor` never imports `body`. `mobile/` shares no code with either,
only the HTTP and WebSocket messages, so it can become a repository of its own.

## The Body

- **Threads.** SDL needs the main thread on a Mac, so the window runs there and the
  event loop (uvicorn, `Talk`) in a second thread. Orders for the face go through a
  queue that `Robot.tick()` empties before each frame; `Robot.call()` goes the other
  way. Neither side touches the other's objects. The sound card has its own callback.
- **Face.** `assets/expressions.json` is the only list of expressions. `pose.py` moves
  numbers, `drawing.py` draws them with OpenCV into a plain RGB array, and `window.py`
  copies the array to the screen. Another display only needs another `window.py`.
  Drawing takes 0.4 ms at 1024 x 600 on a Mac.
- **Lips, words and faces** follow the sound that has really been played: the speaker
  reports its position minus the latency of the sound card.
- **Hearing.** Silero VAD finds the voice. At a 0.35 s pause transcription starts
  provisionally; at 0.8 s of silence the turn is committed, otherwise dropped.
- **Interrupting.** See [below](#interrupting-dora).
- **No camera.** `Robot` turns `model_visual_requests` off; a turn that needs a picture
  ends with a spoken sentence saying there is no camera.

Measured on a Mac, 2026-12-26: 17.9 ms between frames (median, 21 ms at most) at
2048 x 1200; speech starts 0.7-1.0 s after the last word of a synthetic voice. Not
measured: an ARM board, real speakers in a room.

### Interrupting DORA

`body/audio/echo.py` takes her voice out of the microphone in two steps:

1. `EchoFilter`, a frequency-domain Kalman filter in numpy, subtracts what it has learned
   of loudspeaker and room (about 20 dB). It leaves people unharmed, so this is the
   sound that is transcribed.
2. WebRTC's AEC3 (`pywebrtc-audio`) mutes the rest, and people with it. It is used only
   to decide whether anybody speaks. Alone it missed 18 of 31 people when the
   loudspeaker was 8 dB louder than they were, and doubled the word errors.

Both need the sound played at the moment of each recorded frame. `PlayedSound` finds it
by the sound card's own times and follows the drift between two devices.

What happens then, in `body/talk.py`:

- One frame that could be a voice makes DORA speak softly (20%) for 0.8 s, which makes
  the next frames clearer. Four clear frames out of six hold her in the middle of the
  word. They count only if more is left than her own voice usually leaves here.
- The utterance becomes a second turn beside the held one. Its first `Transcript` ends
  the held reply. Without words, from somebody who is not the owner, or after 6 s
  without a decision, she goes on from the same sample.
- Her echo ends when she falls silent and a person goes on speaking. An utterance that
  does not is ignored unless it asks her to stop: it is an echo, or a "hm".
- An interruption that only asks for silence ends the reply without a new one
  (`body/interruption.py`).
- History keeps only the part of a reply that was heard, marked as interrupted.
- Until 3 s of her voice have been learned she does not listen while speaking.
  `VOICE_INTERRUPT=false`, or a missing package, keeps it that way.

Simulated, 2026-12-26: 31 Common Voice speakers in echoing rooms, a distorting
loudspeaker, one sentence each, spoken over DORA:

| Echo louder than the person by | Falls silent after (median / 80%) | Missed | Word errors (alone: 15%) |
|---|---|---|---|
| 0 dB | 0.19 / 0.23 s | 0 | 17% |
| 8 dB | 0.20 / 0.25 s | 1 | 20% |
| 14 dB | 0.22 / 0.38 s | 1 | 29% |

Speaking alone for 23 minutes she paused by mistake 4 times, all in one loud run within
its first 10 s; with a badly distorting loudspeaker, 7 times in 8 minutes. The owner's
voice is recognized almost as well as alone (84% against 87% at 8 dB). Both steps cost
under 2 ms for each 32 ms of sound on a Mac. Not measured: a real room, real
loudspeakers, a Cortex-A53, where this may be too slow.

## The Phone

Wi-Fi was chosen over Bluetooth: a phone page needs no app, iOS browsers have no Web
Bluetooth, and lists of memories are too much for it. Bluetooth is worth adding later
for one thing: giving a new robot its first Wi-Fi password.

- The robot listens on every address of the machine, so everything is closed unless
  the phone is paired. `PhoneGate` is plain ASGI around the whole application, so routes
  added later are closed too. Open are only `/`, `/mobile/*` and `POST /api/pair`.
- Pairing: six digits and a QR code on the robot's own screen, valid 10 minutes and once.
  The code is behind `#` in the address, which browsers do not send. After 5 wrong
  codes there is a new one and a rest of 30 s.
- The phone keeps a random key in an `HttpOnly`, `SameSite=Strict` cookie. The robot keeps
  only its SHA-256 in `data/robot/phones.json` (0600), for at most 10 phones. "Forget all
  phones" also ends open connections.
- WebSockets and requests that change something must come from the same origin.
- Traffic is plain HTTP: whoever can read the Wi-Fi can read it. A product needs
  encryption here.
- `/ws/control` sends the robot's state after each change and takes orders
  (`body/api.py`). The phone never sends or receives sound. A mark on the robot's screen
  shows while the microphone is open.

## Provider Ports

```python
class SpeechToText(Protocol):
    def warmup(self) -> None: ...
    async def transcribe(self, wav_path: Path) -> str: ...

class StreamingTextToSpeech(Protocol):
    sample_rate: int
    def warmup(self) -> None: ...
    def stream_pcm16(self, text: str) -> AsyncIterator[bytes]: ...

class StyledTextToSpeech(StreamingTextToSpeech, Protocol):  # optional
    speaks_styles: bool
    def stream_pcm16(
        self, text: str, *, style: VoiceStyle = VoiceStyle.NORMAL
    ) -> AsyncIterator[bytes]: ...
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

- With `SPOKEN_LANGUAGES=en,vi`, `WhisperLanguageIdentifier` uses `models/faster-whisper/tiny` and
  `detect_language` before any STT model runs.
- `LanguageRoutedSTT` accepts only `en` and `vi` above the configured minimum
  confidence. Unsupported languages return an empty transcript without calling
  an STT provider, DeepSeek, memory, or TTS.
- English (only with `SPOKEN_LANGUAGES=en,vi`) uses `models/faster-whisper/base.en` by default, or NVIDIA Parakeet
  TDT 0.6B v3 (`STT_ENGINE_EN=sherpa_parakeet`) where RAM allows.
- Vietnamese uses the local Gipformer 1.5 68M INT8 Zipformer transducer
  through the Sherpa adapter.
- `SherpaOfflineSTT` runs every sherpa-onnx family the app supports: Zipformer
  (`sherpa_zipformer`), Parakeet (`sherpa_parakeet`), Qwen3-ASR
  (`sherpa_qwen3`), and Cohere Transcribe (`sherpa_cohere`).

STT bake-off (2026-12-16, Mac CPU, 4 threads, int8). English: 73 clean
LibriSpeech clips + 120 with household/babble/fan noise. Vietnamese: 240
GigaSpeech2 clips clean and noisy. Noise: 136 noise-only clips.

| Model | en clean / noisy WER | vi clean / noisy WER | p50 | RAM | Noise-only clips with text |
|-------|----------------------|----------------------|-----|-----|----------------------------|
| Whisper base.en | 9.2% / 14.1% | - | 458 ms | 0.4 GB | few |
| Parakeet TDT 0.6B v3 | 3.0% / 4.1% | - | 120 ms | 1.5 GB | 28/136, 1 past the gate |
| Cohere Transcribe 2B | 2.1% / 2.4% | 12.5% / 16.7% | 523 ms | 3.9 GB | 110/136 ("Thank you.") |
| Qwen3-ASR 0.6B | 4.3% / 6.8% | 15.1% / 19.7% | 577 ms | 3.0 GB | 46/136 |
| Whisper large-v3-turbo | 4.3% / 4.5% | 15.5% / 19.7% | 3.9 s | 1.6 GB | - |
| Gipformer 1.5 68M | - | 7.5% / 9.2% | 87 ms | 0.5 GB | - |

Cohere Transcribe is the most accurate English model but invents "Thank you."
from silence and noise and reports no confidence to gate it, so Parakeet is
the English choice. Gipformer stays for Vietnamese: the LLM-decoder models
drop sentence endings. Cohere Transcribe 2.0 nano needs a sherpa-onnx newer
than 2.0.4. Young children's speech stays hard for every model tested.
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

### Chotu-TTS (default)

`TTS_ENGINE=chotu` (the default) selects `ChotuOnnxTTS`: a ~1.2 MB int8
streaming ONNX graph exported by the Chotu-TTS Vietnamese fork, one voice
vector, and `vocab.json`. One voice speaks both languages, so a reply never
switches models mid-sentence. Text goes through `chotu_g2p` (the fork's
phonemizer, `uccharan==1.2.2`): Vietnamese syllables get tone tokens and
English words inside them are read as US English; all-English sentences use
US English phonemes (`TTS_CHOTU_ENGLISH`). The graph runs chunk by chunk with
its recurrent state (first chunk 2 phonemes, +8 per step, 16 phonemes of
lookahead). Each sentence starts from fresh state; barge-in stops between
sentences, which take milliseconds.

| Engine (Mac M1, 1 thread) | RSS | Synthesis | WER vi / vi+en / en |
|---------------------------|-----|-----------|---------------------|
| Chotu int8 | ~100 MB | RTF 0.007, 15-30 ms a sentence | 2% / 19% / 11% |
| VieNeu v3 Nano + Piper p270 | ~630 MB | RTF 0.26 | 2% / 38% / 1% |

WER from Whisper large-v3-turbo on 4 Vietnamese, 5 mixed and 15 English DORA
sentences (2026-12-24). English is the weak side: the voice was fine-tuned on
Vietnamese conversation. `TTS_CHOTU_LANGUAGES=vi` keeps English on Piper.
Missing files log a warning and keep Piper, which stays downloaded as the
fallback.

### Voice Styles

`TTS_STYLES=true` (the default) lets the voice carry the feeling the face shows.
`application/voice_style.py` maps the expression of a sentence to one of six
styles; sentences without a tag go on in the last one, as the prompt tells the
model. There is no tired, bored, pained or sad style: caring faces are spoken
gently, and safety turns can only be normal, gentle or serious. Fixed sentences
(`CannedSpeech`) and clients without a face always get the normal voice.

`speak()` in `ports/tts.py` passes `style` only to engines with
`speaks_styles`; Piper and the cloned voice speak as before. In Chotu,
`adapters/tts/chotu_styles.py` turns three constants of the graph (mean and
spread of log f0, bias of log duration) into inputs when the file is loaded;
the file on disk is not changed. The vocoder renders the new pitch itself, so
there is no time stretching, extra delay or seam, and the normal style is
identical to the unstyled voice to the last bit. Loudness is a gain with a soft
knee. An export without these constants logs a warning and keeps one style.

| Style | Pitch | Pitch range | Length | Loudness | WER vi | Speaker cosine |
|-------|-------|-------------|--------|----------|--------|----------------|
| normal | 115 Hz | x1.00 | x1.00 | 0 dB | 1.9% | 0.77 |
| happy | +1.5 st | x1.14 | x0.96 | +1.3 dB | 1.9% | 0.75 |
| excited | +2.5 st | x1.19 | x0.91 | +2.4 dB | 1.9% | 0.72 |
| curious | +1.0 st | x1.26 | x1.03 | +0.2 dB | 0.8% | 0.76 |
| gentle | +0.3 st | x1.02 | x1.10 | -2.5 dB | 2.7% | 0.77 |
| serious | -1.2 st | x0.95 | x1.06 | +0.3 dB | 2.3% | 0.76 |

Measured 2026-12-25 on 30 Vietnamese sentences (263 words) with Gipformer and
CAM++; the cosine compares different sentences with the normal voice (Piper's
Vietnamese voice: 0.24). First audio changes by at most 1.5 ms (median, 120
sentences) and CPU stays near 8 ms per second of audio. Whether listeners
recognise the styles has not been tested.

### Optional Cloned Voice

`TTS_ENGINE=vieneu_clone` selects `VieneuCloneTTS` (VieNeu-TTS v3, ONNX
Runtime, no PyTorch, Apache-2.0). `scripts/enroll_voice.py` turns a 3-10 s
clip into a profile (speaker embedding + reference codes) once, offline; the
runtime loads only the profile, never the recording.

| Model | Rate | Runtime RSS (Mac) | First audio (Mac) | Round-trip WER en / vi |
|-------|------|-------------------|-------------------|------------------------|
| v3 Turbo (default) | 48 kHz | 1.1-1.4 GB | 0.3-0.4 s | 8% / 4% |
| v3 Nano | 24 kHz | ~0.4 GB | 1.4-1.9 s | 41% / 8% |
| Piper (not cloned) | 22.05 kHz | 120-220 MB | fast | 1% / 2% |

WER comes from 12 English and 12 Vietnamese DORA sentences, synthesized and
transcribed by the app's own STT (2026-12-16, one 8 s reference clip). Most
remaining Turbo errors are the first word of a sentence and the name "DORA".
The reference clip matters: other 8 s windows of the same recording gave
16-27% English WER. Likeness (speaker-embedding cosine to the real speaker,
two independent models) rose from 0.46 to 0.65, against 0.70 for the speaker's
own clips, once the reference kept only that speaker's speech, cut pauses, and
skipped the denoiser; English WER rose with it, since a child-like voice is
less crisp.

Enrollment peaks at 1.1 GB (Nano) or 2.2 GB (Turbo), so run it on a desktop.
`TTS_CLONE_LANGUAGES=auto` (default) follows the profile: Turbo speaks English
and Vietnamese; Nano speaks Vietnamese only. An explicit list or a Nano
profile wraps the clone in `LanguageRoutedTTS`: listed languages use the
cloned voice, resampled to Piper's 22.05 kHz so the turn keeps one
`tts_start.sample_rate`; the others stay on Piper. A missing
package or profile logs a warning and keeps Piper. Turbo uses fp32 because
its int8 graph needs x86 VNNI. Fixed English safety replies spell out
negations ("is not", "do not"): both clone models blurred "can't" into "can"
in an STT round trip, while Piper did not.

The clone also copies the reference's pace. A slow 6-year-old reference made
DORA speak 2.4x slower than Piper. `enroll_voice.py --tempo 1.3` speeds the
reference up (pitch kept) before enrollment: 26% shorter English and 21%
shorter Vietnamese audio, and as much less generation work, with the same
clarity and slightly less likeness. Beyond 1.3x clarity drops fast (1.6x:
English WER 31%, 1.9x: Vietnamese WER 16%).

### Voice Transcript Gate

Noise, sound effects, and unclear audio can pass the VAD and come back
from STT as filler, loops, or text. `domain/transcript_gate.py` decides whether
a voice transcript is worth answering; a rejected voice turn ends with
`empty_transcript` and the LLM is never called. Typed text is never gated.

- Rules: no letters, non-Latin script, sound captions (`[Music]`, `LAUGHTER`),
  known Whisper phrases ("Thanks for watching"), filler only ("uh", "ờ"),
  repetition loops ("Hey! Hey! Hey!").
- Confidence: STT adapters return `ScoredTranscript` with the decoder's mean
  token log-probability (Whisper `avg_logprob`, Gipformer `ys_log_probs`).
  Defaults `STT_MIN_CONFIDENCE_EN=-1.0` and `STT_MIN_CONFIDENCE_VI=-0.45`.
- Short answers ("yes", "không", "ừ") are kept: they mean something after a
  question.
- Calibration (2026-12-16): all 324 real en/vi speech clips (clean, noisy, a
  child) kept except one already misrouted; noise-only clips answered dropped
  from 8 to 4 of 96 (lone "Ừ"). Background talkers remain real speech to STT
  (32 of 40 still answered); that needs speaker or direction detection.
- No server-side denoiser: GTCRN before STT raised Gipformer WER on every
  noisy condition (household 5 dB 8.9% -> 10.5%, babble 10 dB 9.5% -> 12.6%)
  and did not help clean speech. The robot
  removes only DORA's own voice.

## DeepSeek Boundary

- `DEEPSEEK_MODEL` accepts only `deepseek-flash`.
- Text and image calls share one base URL, model, and API key.
- The adapter calls Chat Completions with SSE streaming.
- Only standard `choices[].delta.content` reaches the application.
- Thinking/reasoning-only fields are never returned to users or TTS.
- Local model files and provider SDK objects stay out of application code.

## Spoken Language Policy

- `SPOKEN_LANGUAGES=vi` (the default) sends every voice turn straight to the
  Vietnamese engine. No language-ID or English model is loaded. On the 1 vCPU
  server Whisper Tiny language ID cost 1.1-1.4 s per spoken turn against
  0.2-0.4 s for Gipformer, which is why typing felt instant and speaking did not.
- `SPOKEN_LANGUAGES=en,vi` restores language ID and routing. A bilingual STT
  model can later replace the Vietnamese one behind the same `SpeechToText` port.

The rest of this section applies to typed text and to replies.

- `robot/tutor/domain/language.py` detects the dominant supported language using
  Vietnamese characters and deterministic word signals.
- `COMPANION_LANGUAGE=auto` uses English only as the fallback for ambiguous
  empty or very short input.
- `BehaviorDecision.response_language` is selected per turn.
- Behavior guidance instructs the model to answer in the detected language and
  mirror the dominant language when the child mixes English and Vietnamese.
- TTS cleans Markdown/URLs and suppresses scripts neither Piper voice supports.

## Scene And Owner Awareness

`application/scene.py` runs next to STT on each voice turn and turns what it
finds into prompt guidance. It adds no WebSocket events and no fixed replies.

- Noise: `domain/sound.py` compares background with voice level inside the clip.
  From 75%, or from 40% when Gipformer's own confidence is low, the reply
  suggests a way to reduce noise, at most every 3 minutes. A noisy turn with no
  recognizable word is answered at most every 30 seconds.
- Voice: `application/owner_identity.py` compares a ReDimNet2-B3 embedding
  (`assets/speaker/`) with the enrolled samples: owner, other, or unsure. With
  `OWNER_ONLY=true` (the default) another speaker's turn ends as
  `empty_transcript` with `reason: not_owner`, before any LLM call. With `false`,
  another speaker's turn neither reads nor writes the owner's memories. Unsure
  gets the open memories only, except right after the owner spoke with nobody
  else around: then a short word or a likely voice still counts as the owner.
- Samples belong to the model that made them. After a change of model they count
  as unsure and the phone asks the owner to record again.

  Measured 2026-12-26 on 133 Vietnamese speakers of Common Voice (5 enrolled
  clips, 1,261 other clips; median 2.4 s). Miss: the owner's clips refused when 1%
  of other people's pass:

  | Model | EER | Miss, whole clip / 1.2 s / voices behind (10 dB) | 3 s clip on a 1-vCPU server |
  |---|---|---|---|
  | CAM++ zh-en (before) | 7.0% | 15.7 / 18.1 / 24.0% | 93 ms |
  | ReDimNet2-B2 | 8.7% | 17.7 / 25.5 / 33.5% | - |
  | **ReDimNet2-B3** | 4.6% | 7.5 / 11.8 / 10.7% | 524 ms |
  | ReDimNet2-B6 | 4.4% | 7.1 / 8.8 / 8.4% | - |
  | ERes2NetV2 | 6.2% | 13.2 / 17.8 / 24.3% | - |
  | WeSpeaker ResNet34 | 7.0% | 16.0 / 24.2 / 30.1% | - |
  | TitaNet-L | 9.6% | 31.6 / 43.1 / 49.6% | - |

  The former rule (0.60) refused 23% / 39% / 45% of the owner's clips. Some
  accounts are shared by several people, so real misses are fewer. Five samples
  beat one: 17% instead of 30% missed at 1.2 s with CAM++, 13% instead of 17%
  with B3. Cutting silence did not help. Not tested: children, siblings.
- Faces: YuNet + SFace (OpenCV) count faces and look for the owner, only in
  Live Vision frames and in pictures a turn already uses. The result is added to
  the live description and the prompt, since the vision model cannot know who
  the owner is. Live Vision resends a still scene every 60 s.
- Speaking first (`SPEAK_FIRST=true`): in Live Vision the client posts a frame to
  `/api/vision/look` every 3 s, once a face is enrolled. The check is local. When
  the owner's face looks happy or sad in two looks in a row, the client starts a
  turn with `initiative: laughing|sad` and that frame, if nobody is talking. The
  vision model confirms the mood, or answers `[[SILENT]]` and the turn ends as
  `empty_transcript` with `reason: nothing_to_say`. DORA asks at most every 3
  minutes (tears after a laugh count anew); the mood never becomes a memory. Such
  a turn has no `transcript` event.
- Nothing is analyzed before the owner enrolls. `data/identity/owner.json`
  (mode 0600) holds embeddings only, never audio or pictures.
- `GET/DELETE /api/identity`, `POST /api/identity/voice`, `POST
  /api/identity/face` enroll and forget samples. Like the
  memory API they need a paired phone. The robot takes voice samples with its own
  microphone (`take_voice_sample`), since that is the one it will listen with.
- This is a convenience, not authentication: a recording can pass as the owner.

Denoising (GTCRN) was tried and left out: it made Gipformer's errors worse.

## One Robot, One Household

There are no accounts: `application/companion.py` holds the one owner's samples, scene,
memories, conversation and turn service. The web version with accounts, login and a
test page is on the `feat/mvp` branch.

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

## Turn Protocol (`/ws/turn`)

The robot calls `TurnService` directly. The socket stays for a client with its own
microphone or camera, such as a later phone app, and needs pairing like everything
else. The events are the same in both cases; "browser" below is that client.

Preserved:

- `/api/health` and `/ws/turn`;
- one JSON config frame followed by binary audio for audio turns;
- `transcript` before assistant `text_delta`;
- `tts_start` before the first binary audio chunk;
- little-endian PCM16, one channel, with the advertised sample rate;
- `text_done` and `tts_done`, plus typed errors;
- `vision_request` / `vision_response` on the same socket;
- disconnect, stop-audio, barge-in, and queue shutdown behavior.

Added without changing the above:

- Early speech recognition. When the speaker first pauses (350 ms of
  silence), the browser may send the utterance so far with
  `"await_commit": true`. The server transcribes it during the rest of the
  end-of-speech silence but emits nothing, not even an error, until the
  browser sends `{"type":"commit"}`; `{"type":"cancel"}`, a closed socket,
  or 20 s without a commit drops the turn. If the speaker goes on, the
  browser cancels and later sends the full utterance as usual. This saves
  about 0.65 s plus connection and upload time; measured word error rate
  is unchanged (6.86% vs 6.60% on 23 clips, within noise-to-noise variation).
- Early reply (`application/early_reply.py`). The model may start before the
  turn is committed (`REPLY_BEFORE_COMMIT`) and while the safety model judges
  ambiguous words (`REPLY_DURING_SAFETY`). The reply is held in memory. Once
  the turn is committed and safety has decided, the turn is planned as always,
  and the held reply is used only if it answers exactly the same request
  (messages, images, tools); any difference, such as safety guidance, drops it.
  Until then no event is sent, no tool runs, no memory is stored or marked as
  used, and the scene is only read through a copy. It is not started for words
  the rules already flag, a bare name call, an ignored speaker, or a turn with
  pictures. Measured on a Mac, 2026-12-25, from the end of speech with 1 s of
  silence: first audio 1.6 s -> 1.05 s median (n=47 each, interleaved);
  ambiguous typed turns 1.07 s -> 0.72 s (n=21 each). A turn dropped before its
  commit costs about 2000 prompt tokens (1800 cached) and 0-30 reply tokens.
  Committing at 0.7 s instead of 1 s then gained nothing (1.10 s, n=16): the
  model, not the silence, is the limit, so the end of speech stays as it was.
- TTS pacing. Sentence-level engines may receive a long sentence in clause
  pieces when it would not be synthesized before the queued audio ends
  (`application/tts_pacing.py`). Event order and PCM framing are unchanged.

## Vision And Privacy

The robot has no camera yet. These rules hold for `/ws/turn` clients and for the
camera to come.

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

- The conversation is bounded, kept in memory only, and gone after a restart; the
  mind keeps the newest 20 and uses `HISTORY_LIMIT` of them.
- SQLite stores only permitted long-term memories. Kinds follow Hindsight's
  memory networks, adapted for a child companion: `profile`, `preference`,
  `fact` (about the user), `object` (where a thing is), `event` (with a date),
  `episode` (a shared moment or learning progress,
  expires after `MEMORY_EPISODE_TTL_DAYS`), and one `summary` (reflected
  profile).
- **Retain** (`application/memory_consolidator.py`): explicit commands ("remember
  that", "my name is") are stored by rules before `text_done`. After the turn,
  a background task sends the exchange plus related known memories to a
  low-temperature JSON completion through the `StreamingChatModel` port
  (`ProviderSet.memory_llm`). Candidates pass the same sensitive filter,
  deduplication, and item limit. One model call runs at a time; excess work is
  dropped; failures never reach the turn. Each candidate may carry entities and
  an event time, replace a known memory it contradicts, or forget one; the model
  can only point at memories it was shown.
- Visual turns (image or live-camera context) never pass the reply to retain,
  so scene details cannot enter long-term memory. Memory-control and safety
  turns skip retain entirely.
- **Recall** (`application/memory_manager.py`, word and day matching in
  `application/memory_recall.py`): weighted reciprocal-rank fusion of keyword
  (BM25 over words, tone-free forms and word pairs), semantic, shared-entity,
  temporal ("last time", "hôm qua" -> recent episodes), named-day (also
  weekdays, weekends, months, and without accents), pinned (importance >= 0.9)
  and upcoming-event (36 h) rankings. The keyword ranking counts more the more
  of the question it covers; pinned and upcoming memories only fill free places.
  Dates use `COMPANION_TIMEZONE`. The summary is always included as context.
- An older memory about the same single-valued thing (where an object is, a
  favourite, a plan that moved) is left out of recall when extraction forgot to
  replace it. This is judged before the sharing filter, so someone else never
  hears an old open fact whose newer version is private. Nothing is deleted, and
  extraction still sees both.
- `MEMORY_EMBEDDING=hashing` (default) compares letters. `minilm` uses
  paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0, quint8, 118 MB) on one CPU
  thread; `runtime/embeddings.py` falls back to hashing when its files are
  missing or broken. Each row stores the `embedding_model` of its vector (NULL =
  hashing). Vectors of another model are never compared: they are remade in the
  background at startup and a few per search, only the vector is written, and
  the words find the memory meanwhile. Duplicates under `minilm` need the same
  words, because close meaning ("thích nước cam" / "thích nước chanh") is not a
  duplicate.

Recall on an invented child (2026-12-25, `robot/scripts/eval_memory.py`, 60 memories,
held-out half: 71 questions with an answer, 10 without; the best 5 returned):

| | Before | Fixed rankings, `hashing` | Fixed rankings, `minilm` |
|---|---|---|---|
| Right memory in 5 | 72% | 80% | 96% |
| MRR | 0.55 | 0.71 | 0.87 |
| Asked in other words (n=20), in 5 | 35% | 35% | 85% |
| About a day (n=8), in 5 | 38% | 100% | 100% |
| Outdated memory returned (n=7) | 6 | 0 | 0 |
| Memories returned when none fits | 5.0 | 5.0 | 3.8 |
| Added memory use | - | - | ~430 MB |

The set is small and by one author, so differences of a few points mean nothing.
multilingual-e5-small (MIT, 118 MB) was close behind (90%, MRR 0.81).
- **Reflect**: after `MEMORY_REFLECT_EVERY` changed memories, or on
  `POST /api/memories/reflect`, the memories are consolidated into the single
  summary. It is editable and deletable like any memory.
- Prompt policy lives in `domain/memory_prompts.py`; `MEMORY_REASONING=rules`
  or a missing API key disables model-based memory and keeps the rules.
- Sensitive identifiers are rejected; `name` is never set automatically.
- Users can inspect, edit, delete, clear, group, compact, and reflect memories.

## Child Safety Flow

`robot/tutor/orchestration/safety_flow.py` is a LangGraph `StateGraph`, compiled
once at startup, that runs before behavior arbitration on every turn:

```text
START -> screen --(nothing found)--------------------------------> allow
           |--(ambiguous words, or sad/bullied + classifier)----> classify
           +--(clear rule match)---------------------------------> decide
classify -> decide --(self-harm, abuse, danger now)---> support  (fixed reply)
                   |-(sexual, dangerous instructions)-> redirect (fixed reply)
                   |-(risky, violent, bullying, sad,
                   |   private details, rude words)---> guide    (model + guidance)
                   +-(classifier says harmless)-------> allow
```

- Policy lives in `robot/tutor/domain/child_safety.py`: bilingual rules, categories,
  fixed English/Vietnamese replies, model guidance, and the classifier prompt.
- `screen` uses rules only. Patterns are written against everyday child talk
  ("con lạc đà", "bị đánh thức", "guns in Fortnite" are not crises); play
  contexts never trigger a weapons refusal.
- `classify` sends only ambiguous turns ("my phone is dead" vs "I wish I was
  dead") and sad/bullied turns to `ProviderSet.safety_llm` (temperature 0,
  40 tokens, `SAFETY_TIMEOUT_SECONDS`). It may escalate a rule result, never
  soften it; a timeout or error keeps careful guidance.
- `support` replies thank the child, say it is not their fault where
  relevant, point to a trusted adult, and name a free helpline for
  `SAFETY_REGION` (vn: 111 children's helpline, 113/115). `redirect` replies
  decline kindly and offer another activity (rotating). Neither calls the
  voice model; they stream and speak like any reply, with
  `model_used="dora-safety"`, and `text_done` waits for `tts_start` so the
  client keeps the turn until the reply is audible.
- Support, redirect, and serious categories run in Safety mode: no memory
  retrieval or storage, tools, or `[[LOOK]]`. Gentler categories keep the
  normal behavior with guidance; memory storage and tools are off.
- The flow adds ~1.5 ms per turn on a development Mac. If LangGraph cannot be
  imported, or the flow raises, `BehaviorOrchestrator` applies the same rules
  and fixed replies without the graph. `/api/health` reports `safety_flow`
  (`langgraph` or `rules`) and `safety_classifier`.

## Voice-Agent Workflows (MCP Tools)

DORA can run *workflows*: tasks that need outside data, such as a web search
for current news. They live in `robot/tutor/orchestration/`:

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
  `robot/tutor/adapters/mcp/`. stdio servers get only a minimal environment plus
  their own `env`, so provider keys never reach them. Servers are discovered
  in the background at startup; `/api/health` lists active workflows in
  `tools`.

Adding a workflow: write a class with `spec`, `announcement(language)` and
`async run(arguments) -> str` in `robot/tutor/orchestration/workflows/`, and build
it in `ToolAgent._build_workflows`. A single MCP tool needs no code:
`TOOL_WORKFLOWS=web_search,mcp:weather.get_forecast`.

## Decisions

| Decision | Rationale |
|----------|-----------|
| Use Pipecat local Whisper/Piper services | Removes duplicate speech runtimes while retaining a provider-neutral application boundary |
| Run Tiny Whisper LID before STT | Avoids running one multilingual model for every language; comparing only en/vi keeps short child phrases from being dropped |
| Use English Base + Vietnamese Sherpa Zipformer | Faster English decoding and a compact Vietnamese-specialized model |
| Keep routed STT models lazy | Avoids loading both language models unless both languages are used |
| Draw the face in Python instead of a kiosk browser | One process and no Chromium (300-500 MB) on a small board; the drawing matches the browser version |
| Control page over Wi-Fi, not Bluetooth | See [The Phone](#the-phone) |
| Keep Whisper Tiny LID instead of ECAPA-TDNN | Avoids PyTorch runtime overhead and ECAPA's documented weakness on children's speech |
| Use English high + Vietnamese medium Piper | High English quality and the best available official Vietnamese Piper voice |
| Cache one Piper service per language | Removes voice-switch load stalls without duplicating models per request |
| Use DeepSeek Flash for text and vision | One remote reasoning/image provider matches the companion contract |
| Keep `/ws/turn` | Clients with their own microphone or camera can come back without a new protocol |
| Write the tool loop directly instead of LangGraph | The graph has three nodes; avoiding langchain-core keeps RAM and startup low on Cortex-A53 |
| Use LangGraph for the child-safety flow (requested 2026-12-16) | Explicit, inspectable support/redirect/guide branches; measured cost ~37 MB RSS and a ~2 s import on a Mac, paid once at startup; rules keep working without it |
| Optional VieNeu-TTS cloned voice, Piper by default | Local, torch-free, bilingual cloning; Turbo (default) is clearest in en and vi but needs ≥4 GB; Nano fits 2 GB for Vietnamese |
| Adopt Hindsight ideas, not the Hindsight service | Retain/recall/reflect improve memory without PostgreSQL, a second server, or extra resident RAM on the 2 GB target |

## Non-Goals

- No separate STT/TTS microservices.
- No cloud speech fallback.
- No local reasoning model on the 2 GB edge target.
- No WebSocket protocol redesign in this migration.
- No image persistence.
