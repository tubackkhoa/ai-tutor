from __future__ import annotations

import asyncio
import queue
import tempfile
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from subprocess import CalledProcessError

from tutor.application.events import (
    AudioChunk,
    EmptyTranscript,
    TextDelta,
    TextDone,
    Transcript,
    TtsDone,
    TtsStarted,
    TurnError,
)
from tutor.application.text_stream import SentenceTTSSplitter
from tutor.contracts.ws_turn import TurnConfig
from tutor.domain.messages import build_messages
from tutor.domain.speech_text import clean_for_tts, extract_english_for_tts
from tutor.ports.audio import AudioProcessor
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.llm import StreamingChatModel
from tutor.ports.stt import SpeechToText
from tutor.ports.tts import StreamingTextToSpeech

_QUEUE_DONE = object()


class TurnService:
    """Orchestrate one STT -> streaming LLM -> streaming TTS voice turn."""

    def __init__(
        self,
        *,
        audio: AudioProcessor,
        stt: SpeechToText,
        llm: StreamingChatModel,
        tts: StreamingTextToSpeech,
        history_limit: int = 6,
    ) -> None:
        self._audio = audio
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._history_limit = history_limit

    async def stream(
        self,
        config: TurnConfig,
        audio_bytes: bytes,
    ) -> AsyncIterator[
        Transcript
        | TextDelta
        | TtsStarted
        | AudioChunk
        | TextDone
        | TtsDone
        | EmptyTranscript
        | TurnError
    ]:
        if not audio_bytes:
            yield EmptyTranscript()
            return

        cancel_event = threading.Event()
        sentence_queue: queue.Queue[str | None] = queue.Queue()
        audio_queue: queue.Queue[bytes | Exception | None] = queue.Queue()
        event_queue: asyncio.Queue[object] = asyncio.Queue()
        tasks: list[asyncio.Task[None]] = []

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                try:
                    wav_path = await asyncio.to_thread(
                        self._audio.prepare,
                        audio_bytes,
                        config.suffix,
                        Path(temp_dir),
                    )
                except CalledProcessError:
                    yield TurnError(
                        "Không đọc được audio. Hãy kiểm tra ffmpeg và microphone."
                    )
                    return

                user_text = await asyncio.to_thread(
                    self._stt.transcribe,
                    wav_path,
                )

            if not user_text:
                yield EmptyTranscript()
                return

            yield Transcript(user_text)

            try:
                tts_sample_rate = await asyncio.to_thread(lambda: self._tts.sample_rate)
            except Exception as exc:  # noqa: BLE001 - provider boundaries vary
                yield TurnError(str(exc))
                return

            worker = threading.Thread(
                target=self._tts_worker,
                args=(
                    sentence_queue,
                    audio_queue,
                    cancel_event,
                ),
                daemon=True,
            )
            worker.start()

            tasks = [
                asyncio.create_task(
                    self._produce_llm_events(
                        config,
                        user_text,
                        sentence_queue,
                        event_queue,
                        cancel_event,
                    )
                ),
                asyncio.create_task(
                    self._consume_tts_events(
                        audio_queue,
                        event_queue,
                        cancel_event,
                        tts_sample_rate,
                    )
                ),
            ]

            pending = len(tasks)
            while pending:
                event = await event_queue.get()
                if event is _QUEUE_DONE:
                    pending -= 1
                    continue
                yield event

            await asyncio.gather(*tasks)
        except Exception as exc:  # noqa: BLE001 - convert to protocol error
            if not cancel_event.is_set():
                yield TurnError(str(exc))
        finally:
            cancel_event.set()
            sentence_queue.put(None)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    def _tts_worker(
        self,
        sentence_queue: queue.Queue[str | None],
        audio_queue: queue.Queue[bytes | Exception | None],
        cancel_event: threading.Event,
    ) -> None:
        try:
            while not cancel_event.is_set():
                sentence = sentence_queue.get()
                if sentence is None or cancel_event.is_set():
                    break

                sentence = clean_for_tts(sentence)
                if not sentence:
                    continue

                for chunk in self._tts.stream_pcm16(sentence):
                    if cancel_event.is_set():
                        break
                    if chunk:
                        audio_queue.put(chunk)
        except Exception as exc:  # noqa: BLE001 - forward worker failure
            if not cancel_event.is_set():
                audio_queue.put(exc)
        finally:
            audio_queue.put(None)

    async def _produce_llm_events(
        self,
        config: TurnConfig,
        user_text: str,
        sentence_queue: queue.Queue[str | None],
        event_queue: asyncio.Queue[object],
        cancel_event: threading.Event,
    ) -> None:
        splitter = SentenceTTSSplitter()
        reply_parts: list[str] = []

        try:
            messages = build_messages(
                user_text,
                [message.model_dump() for message in config.history],
                system_prompt=config.system_prompt,
                history_limit=self._history_limit,
            )

            async for delta in self._llm.stream(messages):
                if cancel_event.is_set():
                    break

                reply_parts.append(delta)
                await event_queue.put(TextDelta(delta))

                for sentence in splitter.feed(delta):
                    sentence_queue.put(sentence)

            for sentence in splitter.flush():
                sentence_queue.put(sentence)

            reply = "".join(reply_parts).strip()
            await event_queue.put(
                TextDone(
                    reply=reply,
                    speech_text=extract_english_for_tts(reply),
                )
            )
        except ProviderUnavailableError as exc:
            await event_queue.put(TurnError(f"Không kết nối được Ollama: {exc}"))
        except Exception as exc:  # noqa: BLE001 - provider boundaries vary
            await event_queue.put(TurnError(str(exc)))
        finally:
            sentence_queue.put(None)
            await event_queue.put(_QUEUE_DONE)

    async def _consume_tts_events(
        self,
        audio_queue: queue.Queue[bytes | Exception | None],
        event_queue: asyncio.Queue[object],
        cancel_event: threading.Event,
        sample_rate: int,
    ) -> None:
        started = False

        try:
            while not cancel_event.is_set():
                item = await asyncio.to_thread(audio_queue.get)
                if item is None or cancel_event.is_set():
                    break

                if isinstance(item, Exception):
                    await event_queue.put(TurnError(str(item), kind="tts_error"))
                    break

                if not started:
                    started = True
                    await event_queue.put(TtsStarted(sample_rate))

                await event_queue.put(AudioChunk(item))

            if not cancel_event.is_set():
                await event_queue.put(TtsDone())
        finally:
            await event_queue.put(_QUEUE_DONE)
