import os
import re
import json
import unicodedata
import wave
import queue
import threading
import subprocess
import tempfile
import asyncio
from pathlib import Path

import httpx
import numpy as np

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    Form,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Parakeet STT
from mlx_audio.stt.utils import load as load_stt_model

# Chatterbox Nano streaming TTS
from chatterbox.tts_turbo_mlx import ChatterboxTurboMLX

# ============================================================
# CONFIG
# ============================================================

BASE = Path(__file__).parent
OUT = BASE / "outputs"
STATIC = BASE / "static"

OUT.mkdir(exist_ok=True)

load_dotenv(BASE / ".env")

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3.5:4b",
)

STT_MODEL = os.getenv(
    "STT_MODEL",
    "mlx-community/parakeet-tdt-0.6b-v3",
)

VOICE_AUDIO = BASE / os.getenv(
    "VOICE_AUDIO",
    "voice/reference.wav",
)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(title="Local AI English Tutor")

app.mount(
    "/static",
    StaticFiles(directory=STATIC),
    name="static",
)


# ============================================================
# MODEL CACHE AND LOCKS
# ============================================================

_stt = None
_tts = None

# STT model access
stt_async_lock = asyncio.Lock()

# Chatterbox model must not be used by multiple
# generation tasks at the same time.
tts_lock = threading.Lock()


def get_stt():
    global _stt

    if _stt is None:
        print(f"Loading STT model: {STT_MODEL}")

        _stt = load_stt_model(STT_MODEL)

        print("Parakeet loaded.")

    return _stt


def get_tts():
    global _tts

    if _tts is None:
        if not VOICE_AUDIO.exists():
            raise RuntimeError(f"Missing reference voice: {VOICE_AUDIO}")

        print("Loading Chatterbox Nano...")

        _tts = ChatterboxTurboMLX.from_pretrained(nano=True)

        # Cache voice conditioning once.
        _tts.prepare_conditionals(str(VOICE_AUDIO))

        print("Chatterbox Nano ready.")

    return _tts


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a friendly, playful, and supportive English-speaking friend for a 6-year-old child.

- Speak naturally using simple, everyday English.
- Be warm, cheerful, patient, and encouraging.
- Keep replies VERY SHORT (usually 1–3 simple sentences).
- Use easy words.
- Avoid emojis, emoticons, and decorative Unicode symbols.
- Never use Markdown formatting.
- Never use asterisks, hashtags, bullet points, or decorative symbols.
- Use normal English punctuation only.
- Write responses that sound natural when read aloud by a text-to-speech voice.
- Do not describe emojis or symbols.
- Talk like a real friend, not a teacher.
- Answer directly and ask occasional simple follow-up questions.
- Help the child learn natural English through conversation.
- Don't correct every mistake. Gently model better expressions when useful.
- If the child speaks Vietnamese, understand their meaning and show how to say it naturally in English.
- Keep conversations safe and age-appropriate.
- Never ask for private information.
Remember: Be a friend first, a teacher second.
Keep it short, simple, natural, and fun.
""".strip()


# ============================================================
# AUDIO CONVERSION
# ============================================================


def is_wav_16k_mono(path: Path) -> bool:
    """
    Fast check so browser-recorded 16kHz mono PCM16 WAV
    can skip spawning an ffmpeg subprocess.
    """
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == 16000
            )
    except Exception:
        return False


def convert_to_wav(src: Path, dst: Path):
    """
    Browser MediaRecorder commonly sends WebM/Opus.
    Convert to 16 kHz mono WAV for Parakeet.
    """
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def prepare_wav(audio_bytes: bytes, suffix: str, tmp_dir: Path) -> Path:
    src = tmp_dir / f"input{suffix}"
    wav = tmp_dir / "input.wav"
    src.write_bytes(audio_bytes)

    if suffix.lower() == ".wav" and is_wav_16k_mono(src):
        return src

    convert_to_wav(src, wav)
    return wav


# ============================================================
# SPEECH TO TEXT - PARAKEET
# ============================================================


def transcribe(wav_path: Path) -> str:
    model = get_stt()
    result = model.generate(str(wav_path))
    return result.text.strip()


# ============================================================
# OLLAMA CHAT
# ============================================================

client = httpx.AsyncClient(timeout=120)


def build_messages(
    user_text: str,
    history: list[dict],
    system_prompt: str | None = None,
) -> list[dict]:
    prompt = (system_prompt or "").strip() or SYSTEM_PROMPT
    messages = [{"role": "system", "content": prompt}]
    messages.extend(history[-6:])
    messages.append({"role": "user", "content": user_text})
    return messages


async def tutor_reply(
    user_text: str,
    history: list[dict],
    system_prompt: str | None = None,
) -> str:
    messages = build_messages(user_text, history, system_prompt)

    response = await client.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.55,
                "num_predict": 120,
                "num_ctx": 2048,
            },
        },
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


# ============================================================
# TTS TEXT EXTRACTION & STREAMING SENTENCE SPLITTER
# ============================================================

NON_TTS_PREFIXES = ("giải thích:", "explanation:")
SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


def clean_for_tts(text: str) -> str:
    """
    Convert LLM output into clean, natural speech text.

    Removes:
    - Emojis
    - Markdown formatting
    - Decorative Unicode symbols
    - URLs
    - Unwanted special characters

    Preserves:
    - English letters
    - Numbers
    - Normal punctuation
    - Natural sentence structure
    """

    if not text:
        return ""

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove Markdown code blocks
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)

    # Remove Markdown links, keep their visible text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Remove Markdown formatting
    text = re.sub(r"[*_`~>#]", "", text)

    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # Remove emojis and other non-English symbols.
    # Keep ASCII letters, numbers, punctuation and whitespace.
    text = re.sub(r"[^\x20-\x7E]", " ", text)

    # Remove unwanted repeated punctuation
    text = re.sub(r"([!?.,])\1+", r"\1", text)

    # Clean spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_english_for_tts(text: str) -> str:
    """
    Chatterbox Nano is English-focused.

    Keep Vietnamese explanations on screen,
    but do not send them to English TTS.
    """
    lines = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if lower.startswith(NON_TTS_PREFIXES):
            continue

        lines.append(stripped)

    return clean_for_tts(" ".join(lines))


class SentenceTTSSplitter:
    """
    Incrementally extracts speakable English sentences from a streaming LLM
    response so Chatterbox TTS can start on sentence 1 while Ollama is still
    generating sentence 2+.
    """

    def __init__(self):
        self.line_buf = ""
        self.pending_speak = ""
        self.skip_line = False
        self.prefix_checked = False
        self.spoken_chunks: list[str] = []

    def feed(self, delta: str) -> list[str]:
        ready: list[str] = []

        for ch in delta:
            if ch == "\n":
                self._finalize_line(ready)
                continue

            self.line_buf += ch

            if self.skip_line:
                continue

            stripped = self.line_buf.lstrip()

            if not self.prefix_checked:
                lower = stripped.lower()
                if any(lower.startswith(p) for p in NON_TTS_PREFIXES):
                    self.skip_line = True
                    self.pending_speak = ""
                    continue
                if len(stripped) >= 13:
                    self.prefix_checked = True
                    self.pending_speak = stripped
                continue

            self.pending_speak += ch

            # Flush on sentence boundary once chunk has meaningful length
            if len(self.pending_speak) >= 14 and SENTENCE_END_RE.search(
                self.pending_speak[-2:]
            ):
                chunk = clean_for_tts(self.pending_speak)
                if chunk:
                    ready.append(chunk)
                    self.spoken_chunks.append(chunk)
                self.pending_speak = ""

        return ready

    def _finalize_line(self, ready: list[str]):
        if not self.skip_line:
            candidate = (
                self.pending_speak if self.prefix_checked else self.line_buf.lstrip()
            )
            lower = candidate.lower()
            if candidate and not any(lower.startswith(p) for p in NON_TTS_PREFIXES):
                chunk = clean_for_tts(candidate)
                if chunk:
                    ready.append(chunk)
                    self.spoken_chunks.append(chunk)

        self.line_buf = ""
        self.pending_speak = ""
        self.skip_line = False
        self.prefix_checked = False

    def flush(self) -> list[str]:
        ready: list[str] = []
        self._finalize_line(ready)
        return ready


# ============================================================
# HOME
# ============================================================


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


# ============================================================
# STREAMING CONVERSATION WEBSOCKET (FAST PIPELINE)
# ============================================================


@app.websocket("/ws/turn")
async def websocket_turn(websocket: WebSocket):
    """
    Single WebSocket per speech turn for lowest latency:
    1. Client sends JSON config: {type: "config", history, system_prompt, filename}
    2. Client sends binary audio (16kHz mono WAV skips ffmpeg completely)
    3. Server streams:
       - {"type": "transcript", "text": "..."}
       - {"type": "text_delta", "delta": "..."}
       - {"type": "tts_start", "sample_rate": 24000, "channels": 1, "format": "pcm_s16le"}
       - binary PCM16 chunks as Chatterbox generates them sentence-by-sentence
       - {"type": "text_done", "reply": "...", "speech_text": "..."}
       - {"type": "tts_done"}
    """
    await websocket.accept()

    ws_lock = asyncio.Lock()
    cancel_event = threading.Event()
    tts_text_queue: queue.Queue[str | None] = queue.Queue()
    tts_audio_queue: queue.Queue[bytes | Exception | None] = queue.Queue()

    async def send_json(payload: dict):
        async with ws_lock:
            await websocket.send_json(payload)

    async def send_bytes(payload: bytes):
        async with ws_lock:
            await websocket.send_bytes(payload)

    try:
        config_raw = await websocket.receive_text()
        config = json.loads(config_raw)

        history = config.get("history", [])
        if not isinstance(history, list):
            history = []

        system_prompt = config.get("system_prompt")
        filename = config.get("filename") or "recording.wav"
        suffix = Path(filename).suffix or ".wav"

        audio_bytes = await websocket.receive_bytes()
        if not audio_bytes:
            await send_json({"type": "empty_transcript"})
            return

        # 1. Prepare WAV (skips ffmpeg when browser sends 16kHz mono WAV) + STT
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            try:
                wav = await asyncio.to_thread(
                    prepare_wav,
                    audio_bytes,
                    suffix,
                    tmp_dir,
                )
            except subprocess.CalledProcessError:
                await send_json(
                    {
                        "type": "error",
                        "message": "Không đọc được audio. Hãy kiểm tra ffmpeg và microphone.",
                    }
                )
                return

            async with stt_async_lock:
                user_text = await asyncio.to_thread(transcribe, wav)

        if not user_text:
            await send_json({"type": "empty_transcript"})
            return

        # Send transcript immediately so UI updates without waiting for LLM/TTS
        await send_json({"type": "transcript", "text": user_text})

        # 2. Prepare TTS worker (runs concurrently with LLM token streaming)
        tts_model = get_tts()

        def tts_worker():
            try:
                with tts_lock:
                    while not cancel_event.is_set():
                        sentence = tts_text_queue.get()
                        if sentence is None or cancel_event.is_set():
                            break

                        sentence = clean_for_tts(sentence)

                        if not sentence:
                            continue

                        for chunk in tts_model.generate_stream(
                            sentence,
                            seed=0,
                            watermark=False,
                        ):
                            if cancel_event.is_set():
                                break

                            audio = np.asarray(chunk, dtype=np.float32).squeeze()
                            if audio.size == 0:
                                continue

                            audio = np.clip(audio, -1.0, 1.0)
                            pcm16 = (audio * 32767).astype(np.int16)
                            tts_audio_queue.put(pcm16.tobytes())
            except Exception as exc:
                if not cancel_event.is_set():
                    tts_audio_queue.put(exc)
            finally:
                tts_audio_queue.put(None)

        worker = threading.Thread(target=tts_worker, daemon=True)
        worker.start()

        # 3. Stream Ollama -> UI + TTS sentence queue
        messages = build_messages(user_text, history, system_prompt)
        splitter = SentenceTTSSplitter()
        full_reply_parts: list[str] = []

        async def stream_llm():
            try:
                async with client.stream(
                    "POST",
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model": OLLAMA_MODEL,
                        "messages": messages,
                        "stream": True,
                        "keep_alive": "30m",
                        "options": {
                            "temperature": 0.55,
                            "num_predict": 120,
                            "num_ctx": 2048,
                        },
                    },
                ) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if cancel_event.is_set():
                            break
                        if not line:
                            continue

                        data = json.loads(line)
                        delta = data.get("message", {}).get("content", "")

                        if delta:
                            full_reply_parts.append(delta)
                            await send_json({"type": "text_delta", "delta": delta})

                            for sentence in splitter.feed(delta):
                                tts_text_queue.put(sentence)

                        if data.get("done"):
                            break

                for sentence in splitter.flush():
                    tts_text_queue.put(sentence)

                full_reply = "".join(full_reply_parts).strip()
                speech_text = extract_english_for_tts(full_reply)

                await send_json(
                    {
                        "type": "text_done",
                        "reply": full_reply,
                        "speech_text": speech_text,
                    }
                )
            except httpx.HTTPError as exc:
                await send_json(
                    {
                        "type": "error",
                        "message": f"Không kết nối được Ollama: {exc}",
                    }
                )
            finally:
                tts_text_queue.put(None)

        async def stream_tts_audio():
            started = False
            while not cancel_event.is_set():
                chunk = await asyncio.to_thread(tts_audio_queue.get)
                if chunk is None or cancel_event.is_set():
                    break

                if isinstance(chunk, Exception):
                    await send_json({"type": "tts_error", "message": str(chunk)})
                    break

                if not started:
                    started = True
                    await send_json(
                        {
                            "type": "tts_start",
                            "sample_rate": tts_model.sr,
                            "channels": 1,
                            "format": "pcm_s16le",
                        }
                    )

                await send_bytes(chunk)

            if not cancel_event.is_set():
                await send_json({"type": "tts_done"})

        await asyncio.gather(stream_llm(), stream_tts_audio())

    except WebSocketDisconnect:
        cancel_event.set()
        tts_text_queue.put(None)
    except Exception as exc:
        cancel_event.set()
        tts_text_queue.put(None)
        try:
            await send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        cancel_event.set()
        tts_text_queue.put(None)
        try:
            await websocket.close()
        except Exception:
            pass


# ============================================================
# HEALTH CHECK
# ============================================================


@app.get("/api/health")
async def health():
    ollama_ok = False

    try:
        response = await client.get(f"{OLLAMA_URL}/api/tags")
        ollama_ok = response.status_code == 200
    except Exception:
        pass

    return {
        "ok": True,
        "ollama": ollama_ok,
        "voice_files_present": VOICE_AUDIO.exists(),
        "stt_model": STT_MODEL,
        "tts_model": "Chatterbox Nano MLX",
        "tts_streaming": True,
        "default_system_prompt": SYSTEM_PROMPT,
    }


# ============================================================
# STARTUP / SHUTDOWN
# ============================================================


@app.on_event("startup")
async def startup_event():
    print("Warming up AI models...")
    await asyncio.to_thread(get_stt)
    await asyncio.to_thread(get_tts)
    print("All models ready!")


@app.on_event("shutdown")
async def shutdown_event():
    await client.aclose()
    print("HTTP client closed.")
