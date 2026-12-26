# AI Tutor Architecture

Status: Pipecat bilingual local voice runtime implemented, 2026-12-11

## Summary

DORA remains a modular monolith behind a small FastAPI entrypoint. Pipecat owns
the language-specific STT and TTS services, while a dedicated local language-ID
adapter routes audio first. DORA keeps provider-neutral
ports for deterministic tests, turn orchestration, camera/memory policy, and
the stable browser protocol.

Text and image completion have one backend: DeepSeek Flash through the
OpenAI-compatible HTTP/SSE adapter. Ollama, alternate provider selection,
OpenVINO STT, and the custom Piper wrapper are removed.

## Runtime Flow

```text
Browser text / microphone / image / Camera Ready / Live Vision
  -> bounded browser conversation history
  -> /ws/turn validated config and optional 16 kHz mono PCM16 WAV
  -> LanguageRoutedSTT
       -> Whisper Tiny language identification
       -> en: Pipecat Whisper base.en
       -> vi: Gipformer 1.5 68M INT8 (Sherpa Zipformer)
       -> en vs vi only (vi pools zh/th/km/... confusions)
       -> unsure: COMPANION_LANGUAGE engine; no speech: empty transcript, no LLM
  -> normalize transcript
  -> ChildSafetyFlow (LangGraph): screen -> classify? -> support/redirect/guide/allow
       -> support/redirect: fixed reply, no memory/camera/tools/model call
  -> BehaviorOrchestrator
       -> English/Vietnamese dominant-language detection
       -> safety, perception, memory, learning, and conversation arbitration
  -> DialogueFlow (LangGraph): perceive -> understand -> arbitrate -> step -> coordinate
       -> told to stop: no reply at all
  -> visual intent request/reuse when needed
  -> ConversationOrchestrator and local SQLite memory
  -> DeepSeek Flash streaming completion
  -> text_delta immediately
  -> sentence splitter
  -> PipecatPiperTTS
       -> English Piper voice or Vietnamese Piper voice
       -> Pipecat PiperTTSService
  -> tts_start + 22.05 kHz little-endian PCM16 chunks
  -> browser Web Audio scheduling
  -> text_done + tts_done
```

The browser still sends one JSON configuration frame and then one binary audio
frame. The backend still emits the existing ordered JSON events and raw PCM16
audio without a WAV header.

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
.
├── app.py
├── tutor/
│   ├── main.py
│   ├── config.py
│   ├── api/
│   │   ├── http.py
│   │   ├── memory.py
│   │   ├── vision.py
│   │   └── ws_turn.py
│   ├── application/
│   │   ├── behavior_orchestrator.py
│   │   ├── conversation_orchestrator.py
│   │   ├── early_reply.py
│   │   ├── events.py
│   │   ├── memory_manager.py
│   │   ├── text_stream.py
│   │   ├── turn_service.py
│   │   ├── voice_style.py
│   │   └── vision_orchestrator.py
│   ├── orchestration/
│   │   ├── agent.py
│   │   ├── dialogue_flow.py
│   │   ├── safety_flow.py
│   │   ├── workflow.py
│   │   └── workflows/{web_search,mcp_tool}.py
│   ├── contracts/
│   │   ├── memory.py
│   │   ├── vision.py
│   │   └── ws_turn.py
│   ├── domain/
│   │   ├── behavior.py
│   │   ├── child_safety.py
│   │   ├── language.py
│   │   ├── messages.py
│   │   ├── prompts.py
│   │   └── speech_text.py
│   ├── ports/
│   │   ├── audio.py
│   │   ├── language_id.py
│   │   ├── llm.py
│   │   ├── memory.py
│   │   ├── providers.py
│   │   ├── stt.py
│   │   ├── tools.py
│   │   ├── tts.py
│   │   └── vision.py
│   ├── adapters/
│   │   ├── audio/pyav.py
│   │   ├── stt/{pipecat_whisper,routed,sherpa_zipformer,whisper_language_id}.py
│   │   ├── tts/{chotu_onnx,chotu_g2p,chotu_styles,pipecat_piper,vieneu_clone,routed}.py
│   │   ├── openai_compatible/{chat,vision,common}.py
│   │   ├── mcp/{client,config}.py
│   │   └── memory/{hashing,onnx_sentence,unigram_tokenizer,sqlite}.py
│   └── runtime/providers.py
├── static/
│   ├── index.html
│   ├── css/
│   └── js/{audio,camera,memory,state,transport,ui}/
├── tests/{unit,contract,integration,browser}/
└── docs/
```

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
(`CannedSpeech`) and browsers without a face always get the normal voice.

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

Noise, sound effects, and unclear audio can pass the browser VAD and come back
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
  and did not help clean speech. The browser already applies WebRTC noise
  suppression, echo cancellation, and gain control.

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

- `tutor/domain/language.py` detects the dominant supported language using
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
  else around: then a short word or a likely voice still counts as the owner. The
  owner's face, alone in view within 15 s, also settles an unsure voice. An unsure
  turn never adds a memory. Words others said are marked as theirs in the history.
- A clip of 0.2-0.8 s of voice is scored too: owner from 0.35, otherwise unsure,
  never other. On 134 speakers this accepts 65-93% of the owner's clips and
  0.2-0.45% of other people's.
- Asked who they are, DORA answers from what the checks really found. With the camera
  on and no fresh face it asks for one frame, compared locally and not sent to the AI.
- Samples belong to the model that made them. After a change of model they count
  as unsure and the page asks the owner to record again.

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

  Background lowers the owner's score but not a stranger's, so the owner needs 0.40 in
  a clear clip, 0.35 from a noise ratio of 0.2 and 0.30 from 0.4, where a clip is also
  judged when little of it stands out. Same 40 songs: owner recognised / other people
  taken for the owner, before and after:

  | Voice over music | Before | After |
  |---|---|---|
  | 15 dB | 90% / 0.3% | 92% / 0.6% |
  | 10 dB | 81% / 0.2% | 93% / 0.8% |
  | 5 dB | 77% / 0.2% | 95% / 1.1% |
  | 0 dB | 52% / 0.2% | 88% / 1.0% |
- Faces: YuNet + SFace (OpenCV) count faces and look for the owner, only in
  Live Vision frames and in pictures a turn already uses. The result is added to
  the live description and the prompt, since the vision model cannot know who
  the owner is. Live Vision resends a still scene every 60 s.
- Speaking first (`SPEAK_FIRST=true`): in Live Vision the browser posts a frame to
  `/api/vision/look` every 3 s, once a face is enrolled. The check is local. When
  the owner's face looks happy or sad in two looks in a row, the browser starts a
  turn with `initiative: laughing|sad` and that frame, if nobody is talking. The
  vision model confirms the mood, or answers `[[SILENT]]` and the turn ends as
  `empty_transcript` with `reason: nothing_to_say`. DORA asks at most every 3
  minutes (tears after a laugh count anew); the mood never becomes a memory. Such
  a turn has no `transcript` event.
- Nothing is analyzed before the owner enrolls. `data/identity/owner.json`
  (mode 0600) holds embeddings only, never audio or pictures.
- `GET/DELETE /api/identity`, `POST /api/identity/voice`, `POST
  /api/identity/face` back the "Nhận diện chủ nhân" panel. Like the memory API
  they are open to anyone unless `AUTH_REQUIRED=true`.
- This is a convenience, not authentication: a recording can pass as the owner.

Denoising (GTCRN) was tried and left out: it made Gipformer's errors worse.

## Access And Profiles

`AUTH_REQUIRED=false` (the default, for tests and a robot of your own) serves one
profile, `default`, to anyone who can reach the server, and logs a warning at
startup. Set it to `true` on any server others can reach.

With `true`, `api/access.py` wraps the whole application as plain ASGI middleware,
so pages, `/static`, `/docs`, WebSockets and routes added later are closed unless
listed in `OPEN_PATHS`. Without a session `/` leads to `/login`, other paths return
401, `/ws/turn` is refused before `accept`, and `/api/health` returns only
`{"status":"ok"}`. WebSockets and requests that change something must come from the
same origin.

- Accounts: `scripts/create_account.py` asks for a password and writes its scrypt
  hash to `data/accounts.json` (0600). There is no sign-up page. Changes apply at
  once; removing an account or changing its password ends its sessions.
- Sessions: the `dora_session` cookie is signed with `data/session.key` (made on
  first start, 0600) and lasts `SESSION_DAYS`. Deleting the key and restarting logs
  everyone out. Logout is remembered in memory only, so a copy of a logged-out
  cookie works again after a restart until it expires; change the password if a
  cookie may have leaked.
- Guessing: 5 failures in 5 minutes per address and profile, 30 for the server,
  then 429 for the correct password too. Unknown profiles and wrong passwords give
  the same answer in the same time.
- Reverse proxy: keep the original `Host` (origin checks compare against it), pass
  `X-Forwarded-For` (else everyone shares one address), and do not expose the
  uvicorn port.

`application/profiles.py` holds one `ProfileServices` per account: owner samples,
scene, memories, consolidator, conversation and turn service, built on first use.
Providers, voice and face models, the safety flow and tools are built once and
shared. Routes must take personal services from `api/session.py: services()`, never
from `app.state`, whose attributes are the default profile's.

```text
data/accounts.json, data/session.key
data/identity/owner.json, data/companion_memory.db   profile "default"
data/profiles/<id>/owner.json, memory.db             one folder per account
.../preferences.json, grown_up.json                  next to each owner.json
.../settings_history.json                            next to each owner.json
```

Data collected before accounts existed stays in `default`, which no account can
open. `create_account.py --id NAME --import-existing` copies it into an account that
has no data yet.

### Grown-ups' PIN

`application/grown_up.py`, `api/grown_up.py`. Optional, one per profile, four digits.
Without one nothing is locked. With one, the `grown_up_only` dependency answers 423
to every route that changes settings, samples or memories, reads memories, or backs
the test page, until this browser gives the PIN. A new route of that kind must use
it; `tests/integration/test_grown_up_api.py` walks all routes.

- The PIN opens one browser for 15 minutes: a random key in the HttpOnly cookie
  `dora_grown_up`, kept hashed and in memory only, so a restart or a logout locks.
- Setting a PIN, or replacing a forgotten one, needs the account's password.
  Without accounts the first PIN is free, and a forgotten one is removed by deleting
  `grown_up.json` next to `owner.json` and restarting.
- Five wrong tries close it for up to five minutes, for that profile only; a new PIN
  set with the password ends the wait. 1111, 1234 and the like are refused.
- A damaged file stays locked.
- The browser part is in `static/js/grown_up/`. While only the face is shown,
  holding the top left corner for 5 s asks for the PIN and leads back.
- It keeps a child out, not an attacker. The system prompt lives in the browser, so
  only the page guards it. The camera, talking and logging out stay open.

### History of settings

`application/settings_history.py`, kept per profile in `settings_history.json` and
served newest first by `GET /api/preferences/history`, behind the PIN. The routes
record a change after it is stored: the age group, voice and face samples, wiping the
samples, and setting, changing, resetting or removing the PIN. A new setting must
record itself too, with a line of words in `static/js/settings/history.js`.

- An entry holds a time, a code, and the values before and after. Never a PIN, a
  password, a sample, a memory or spoken words. Edits of memories are not in it.
- Samples of one kind taken within 10 minutes are one entry. The last 200 are kept.
- A failed write is logged and does not undo the change. A damaged file is put aside
  as `settings_history.damaged` and a new history starts.

### Login by voice and face

A convenience for the test build, off by default and weaker than the password,
which always stays available. It exists only with `FACE_LOGIN=true`,
`AUTH_REQUIRED=true` and `OWNER_RECOGNITION=true`; otherwise its routes and files
are 404 and the login page does not mention it.

1. Someone logs in with the password and ticks "Tin máy này". The `dora_device`
   cookie (random, 30 days) is stored as a hash in `data/devices.json` and opens only
   that profile. A password login without the tick, a new password, or a sixth device
   ends the trust.
2. `POST /api/auth/challenge` returns a random seven-word phrase and a side to turn
   the head to. It is valid once, on that device, for 45 seconds. A device may ask 10
   times in 10 minutes.
3. `POST /api/auth/verify` (multipart: `challenge_id`, `audio` as a 16 kHz mono WAV,
   six JPEG `frames`; 1 MB in all) passes when the transcript is within 25% of the
   phrase, `who_spoke` says owner, every picture shows exactly one face, at least four
   match the owner, and those go from facing the camera to the requested side.

`application/face_login.py` runs every check and answers 401 without saying which
failed; the log names the checks only. 410 means an old challenge, 429 too many
attempts or a busy server (one check at a time), 503 a missing model. Failures count
with wrong passwords, but voice and face stop at 3 of the 5 attempts, and rest for 10
minutes after 3 failures in a row, so they cannot lock the password out. Uploads are
read only from trusted devices, checked before decoding, and kept in memory or in a
temporary folder deleted before the answer.

What can still pass: a video of the owner turning the right way together with a voice
clone or a live imitation of the phrase, fed through a virtual camera. Lips are not
compared with the sound. Counters and challenges are in memory, so a restart clears
them. Accuracy with real people has not been measured.

In the browser `state/session.js` reads `GET /api/auth/me` before the page starts,
adds the profile to the `localStorage` keys, and opens `/login` when a request or a
socket fails because the session ended.

## Noisy Rooms

- `static/js/audio/vad.js` starts and ends utterances by loudness in a quiet room. In a
  loud one (steady noise above 0.015 RMS) the voice model decides instead, and once it
  has recognised a voice, its "no voice" ends the utterance even while a dog barks on.
  Sound without any voice is dropped after 3 s. A TV as loud as the speaker still fails.
- Singing counts as a voice, so loudness decides there: over a background that never
  falls silent, sound below 40% of the utterance's loudest moment is the background
  again, and a voice must be 1.4 times the background to pause DORA's reply. Replayed
  2026-12-26 with 40 songs behind Common Voice sentences (240 scenes with music):
  utterances still open 8 s after the last word fell from 13 to 8, and replies paused
  by a song from 12 to 5. In quiet, 8 of 95 long sentences were cut in two, as before.
- `state/noise_level.js` averages the room without voices. After 20 s above index 5
  DORA speaks 3 dB louder, and returns after 20 s of calm; `audio/playback.js` ramps
  over 2 s and bends peaks instead of clipping them.
- A turn with a simulated voice is never the owner's, even when the two are mixed.

## Test Page

`/admin` (`static/admin.html`, `static/js/admin/`) exists only with
`TEST_CONTROLS=true`; its files and `/api/admin/*` are 404 otherwise.

- It opens in its own window and never touches the microphone. Both pages talk over
  `BroadcastChannel('dora-test:<profile>')`; `state/test_protocol.js` lists what each
  side accepts.
- `state/test_link.js` is the only part the conversation page always loads. With test
  controls it loads `state/test_bench.js`, which obeys the test page, runs
  `audio/sim_mixer.js` and reports each turn. Simulations stop 5 s after the test page
  goes away.
- Changed voices (`audio/pitch_worklet.js`, 5 semitones up or down) and household sounds
  join the microphone's `inputBus` in `audio/capture.js`, never the loudspeaker. Such
  turns carry `simulated`, are marked "GIẢ LẬP" and are not remembered unless allowed.
- The memory panel and the system prompt move to the test page while it is available
  and stay on the conversation page otherwise, so memories can always be managed.
- The server keeps the last 200 `turn_info` entries of a profile in memory, without
  words. Words shown beside them come from the open conversation page.
- A changed voice played over the owner's own voice can still be taken for the owner.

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

## WebSocket Compatibility

Preserved:

- `/`, `/api/health`, and `/ws/turn`;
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

## Session End And Age Group

`state/session_clock.js` decides when a session ends by itself; `main.js` asks it
once a second:

- **Goodbye.** `Step.GOODBYE` sets `ends_session: true` on `text_done` (additive).
  The browser closes the session once the goodbye has been played, with one more
  happy look (`sessionClosed({ goodbye: true })`). Talking, typing or pressing stop
  during the goodbye keeps it open. A visitor's goodbye, a safety reply and words
  about a goodbye ("hôm nay con tạm biệt cô giáo") do not close it.
- **Idle.** Five minutes without an answered turn or a touch. DORA's own thinking
  and speaking are not counted; other people's voices do not reset it.
- **Nobody there.** 60 s of face checks with nobody in view, only while Live Vision
  runs and a face is registered (`looked` in `/api/vision/look`). Any face, answer
  or reply starts the minute again.

Closing this way also turns the camera off. Nothing reopens the microphone or the
camera except a tap: there is no wake word in the browser.

The age group (`domain/age_group.py`: `everyone`, `4-6`, `7-10`) is chosen in the
"Người nói chuyện với DORA" list, kept per profile in `preferences.json` next to
`owner.json`, and served by `GET/PUT /api/preferences`. The dialogue flow reads it
on every turn and adds one length rule as its last word: two sentences of about 12
words, or three short ones; stories, poems and long explanations get a little more
room. Safety replies are not shortened. Nothing said to DORA can change it. The
default is `everyone`, because the owner may be an adult.

## Interrupting DORA

Anyone can speak over DORA while she speaks or thinks. The browser pauses
first and decides later:

- `static/js/state/barge_in.js` holds the reply (`AudioContext.suspend()` in
  `audio/playback.js`) after 160 ms of sound; the active turn stays alive.
- `static/js/transport/turn_pair.js` sends the new utterance on a second
  `/ws/turn` socket. Its first `transcript` promotes that socket and drops the
  old turn. `empty_transcript` without a reason, an error, a too short sound, or
  6 s without an answer lets the reply go on from the same sample. So does
  `not_owner`: a stranger or a singer on the radio cannot take away the reply to the
  owner. Any other reason (`not_addressed`) drops the reply in silence.
- History keeps only the part of a dropped reply that was heard, marked as
  interrupted; the interrupting turn is already sent with that history.
- A second utterance sent before the first has a transcript is joined to it, so
  neither is lost.
- `static/js/state/stop_request.js`: an interruption that only asks for silence
  ends the reply without a new one.
- `static/js/audio/speech_gate.js` keeps barks, birds and fans from pausing her:
  the sound must also score at least 0.5 in three 32 ms windows in a row of a
  Silero model, run in a worker while there is a reply to interrupt or anything to
  hear at all.
  Until the model is loaded, or if it fails or falls behind, loudness decides
  alone. A sneeze, a crying child or a talking TV is a voice and still pauses.
- Turning barge-in off restores the closed microphone and the echo guard.

## Vision And Privacy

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

- Browser history is bounded (12 messages) and remains session-local; the
  server keeps the newest 20 and uses `HISTORY_LIMIT` of them.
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

Recall on an invented child (2026-12-25, `scripts/eval_memory.py`, 60 memories,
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

`tutor/orchestration/safety_flow.py` is a LangGraph `StateGraph`, compiled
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

- Policy lives in `tutor/domain/child_safety.py`: bilingual rules, categories,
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
  browser keeps the turn until the reply is audible.
- Support, redirect, and serious categories run in Safety mode: no memory
  retrieval or storage, tools, or `[[LOOK]]`. Gentler categories keep the
  normal behavior with guidance; memory storage and tools are off.
- The flow adds ~1.5 ms per turn on a development Mac. If LangGraph cannot be
  imported, or the flow raises, `BehaviorOrchestrator` applies the same rules
  and fixed replies without the graph. `/api/health` reports `safety_flow`
  (`langgraph` or `rules`) and `safety_classifier`.

## Voice-Agent Workflows (MCP Tools)

DORA can run *workflows*: tasks that need outside data, such as a web search
for current news. They live in `tutor/orchestration/`:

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
  `tutor/adapters/mcp/`. stdio servers get only a minimal environment plus
  their own `env`, so provider keys never reach them. Servers are discovered
  in the background at startup; `/api/health` lists active workflows in
  `tools`.

Adding a workflow: write a class with `spec`, `announcement(language)` and
`async run(arguments) -> str` in `tutor/orchestration/workflows/`, and build
it in `ToolAgent._build_workflows`. A single MCP tool needs no code:
`TOOL_WORKFLOWS=web_search,mcp:weather.get_forecast`.

## Decisions

| Decision | Rationale |
|----------|-----------|
| Use Pipecat local Whisper/Piper services | Removes duplicate speech runtimes while retaining a provider-neutral application boundary |
| Run Tiny Whisper LID before STT | Avoids running one multilingual model for every language; comparing only en/vi keeps short child phrases from being dropped |
| Use English Base + Vietnamese Sherpa Zipformer | Faster English decoding and a compact Vietnamese-specialized model |
| Keep routed STT models lazy | Avoids loading both language models unless both languages are used |
| Keep browser VAD instead of adding server-side Silero VAD | Audio is already segmented before `/ws/turn`; a second VAD adds work without a streaming transport |
| Keep Whisper Tiny LID instead of ECAPA-TDNN | Avoids PyTorch runtime overhead and ECAPA's documented weakness on children's speech |
| Use English high + Vietnamese medium Piper | High English quality and the best available official Vietnamese Piper voice |
| Cache one Piper service per language | Removes voice-switch load stalls without duplicating models per request |
| Use DeepSeek Flash for text and vision | One remote reasoning/image provider matches the companion contract |
| Preserve `/ws/turn` | Avoids simultaneous backend, protocol, and frontend migration risk |
| Keep browser VAD and playback | Existing Chromium kiosk behavior and barge-in remain stable |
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
