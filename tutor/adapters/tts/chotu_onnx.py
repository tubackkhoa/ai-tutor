"""Chotu-TTS: a ~1 MB streaming ONNX voice for Vietnamese and English.

One voice vector (``vn_*.bin``, 224 float32) speaks both languages, so there is
no switch between two models mid-reply. The graph is called once per phoneme
chunk with its recurrent state; chunks start small (fast first audio) and grow.
Only ``onnxruntime`` and the ``uccharan`` phonemizer are needed; both load when
the voice is first used.

Files, as exported by the Chotu-TTS Vietnamese fork:
- ``*.onnx``: the streaming graph (int8 is ~1.2 MB);
- ``vocab.json``: phoneme symbol -> id, next to the graph by default;
- ``<voice>.bin``: the voice vector; its name picks the accent region
  (``vn_*`` Northern, ``vs_*`` Southern).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.tts.chotu_g2p import (
    EnglishAccent,
    phonemize_english,
    phonemize_vietnamese,
    region_of,
    to_ids,
)
from tutor.adapters.tts.chotu_styles import apply_gain, feeds_for, with_controls
from tutor.domain.language import detect_language
from tutor.domain.speech_text import clean_for_tts
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.tts import VoiceStyle

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
VOICE_DIM = 224
FIXED_INPUTS = frozenset({"phoneme_chunk", "voice_vec", "commit_len"})
# Phonemes passed ahead of each committed piece: the encoder looks 8 ahead and
# the frame decoder a few more. Fewer leaves words less clear.
LOOKAHEAD = 16
FIRST_CHUNK = 2
CHUNK_GROWTH = 8

_SENTENCE = re.compile(r"[^.!?…\n]+[.!?…]*")
_SPOKEN = re.compile(r"[^\W_]")

SessionFactory = Callable[[Path | bytes, int], Any]
Phonemizer = Callable[[str], str]


class ChotuOnnxTTS:
    """Same port as the Piper adapter; one voice for every language."""

    def __init__(
        self,
        model_path: Path,
        voice_path: Path,
        *,
        vocab_path: Path | None = None,
        threads: int = 1,
        english_accent: EnglishAccent | None = None,
        styles: bool = False,
        session_factory: SessionFactory | None = None,
        vietnamese: Phonemizer | None = None,
        english: Phonemizer | None = None,
    ) -> None:
        self._model_path = model_path
        self._voice_path = voice_path
        self._vocab_path = vocab_path or model_path.with_name("vocab.json")
        self._threads = threads
        self._styles = styles
        # The graph's own prosody constants, once it is loaded with styles.
        self._prosody: Mapping[str, float] | None = None
        self._session_factory = session_factory or _create_session
        region = region_of(voice_path.stem)
        self._vietnamese = vietnamese or (
            lambda text: phonemize_vietnamese(text, region)
        )
        # None: English sentences go through the code-switching phonemizer too.
        self._english = english or (
            (lambda text: phonemize_english(text, english_accent))
            if english_accent
            else None
        )
        self._session: Any | None = None
        self._vocab: Mapping[str, int] | None = None
        self._voice: np.ndarray | None = None
        self._load_lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"Chotu-TTS ONNX ({self._voice_path.stem})"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def speaks_styles(self) -> bool:
        return self._styles

    def warmup(self) -> None:
        self._load()
        # First phonemizer call loads its language data.
        self._synthesize(self._phoneme_ids("Xin chào."))

    async def stream_pcm16(
        self, text: str, *, style: VoiceStyle = VoiceStyle.NORMAL
    ) -> AsyncIterator[bytes]:
        text = clean_for_tts(text)
        if not text:
            return
        if self._session is None:
            await asyncio.to_thread(self._load)
        for sentence in split_sentences(text):
            ids = await asyncio.to_thread(self._phoneme_ids, sentence)
            if len(ids) <= 2:
                continue
            # A sentence takes milliseconds; barge-in stops between sentences.
            chunks = await asyncio.to_thread(self._synthesize, ids, style)
            for chunk in chunks:
                if chunk:
                    yield chunk

    def _phoneme_ids(self, sentence: str) -> list[int]:
        english = self._english is not None and detect_language(sentence) == "en"
        phonemize = self._english if english else self._vietnamese
        assert phonemize is not None
        return to_ids(phonemize(sentence), self._loaded_vocab())

    def _synthesize(
        self, ids: list[int], style: VoiceStyle = VoiceStyle.NORMAL
    ) -> list[bytes]:
        session, voice = self._load()
        if self._prosody is None:
            style = VoiceStyle.NORMAL
        controls = feeds_for(style, self._prosody or {})
        return [
            _to_pcm16(apply_gain(audio, style))
            for audio in stream_chunks(session, ids, voice, controls)
        ]

    def _loaded_vocab(self) -> Mapping[str, int]:
        self._load()
        assert self._vocab is not None
        return self._vocab

    def _load(self) -> tuple[Any, np.ndarray]:
        if self._session is None:
            with self._load_lock:
                if self._session is None:
                    self._vocab, self._voice = _read_assets(
                        self._vocab_path, self._voice_path
                    )
                    if not self._model_path.exists():
                        raise ProviderUnavailableError(
                            f"Missing Chotu-TTS model {self._model_path}"
                        )
                    self._session = self._create_session()
        assert self._voice is not None
        return self._session, self._voice

    def _create_session(self) -> Any:
        if self._styles:
            reason = "no prosody constants"
            styled = with_controls(self._model_path.read_bytes())
            if styled is not None:
                model, prosody = styled
                try:
                    session = self._session_factory(model, self._threads)
                except Exception as exc:  # noqa: BLE001 - the plain graph still speaks
                    reason = type(exc).__name__
                else:
                    self._prosody = prosody
                    return session
            self._styles = False
            logger.warning(
                "DORA speaks in one style: %s (%s).", self._model_path.name, reason
            )
        return self._session_factory(self._model_path, self._threads)


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in _SENTENCE.findall(text)
        if _SPOKEN.search(sentence)
    ]


def stream_chunks(
    session: Any,
    ids: list[int],
    voice: np.ndarray,
    controls: Mapping[str, np.ndarray] | None = None,
) -> Iterator[np.ndarray]:
    """Run the streaming graph over ``ids``; fresh state for every call.

    ``controls`` replace constants of the graph for this call.
    """
    inputs = list(session.get_inputs())
    outputs = [output.name for output in session.get_outputs()]
    states = {
        meta.name: np.zeros(
            [dim if isinstance(dim, int) else 1 for dim in meta.shape],
            dtype=np.int64 if "int64" in meta.type else np.float32,
        )
        for meta in inputs
        if meta.name not in FIXED_INPUTS
    }
    position, chunk = 0, FIRST_CHUNK
    while position < len(ids):
        commit = min(chunk, len(ids) - position)
        window = ids[position : position + commit + LOOKAHEAD]
        result = session.run(
            None,
            {
                "phoneme_chunk": np.array([window], dtype=np.int64),
                "voice_vec": voice,
                "commit_len": np.array([commit], dtype=np.int64),
                **states,
                **(controls or {}),
            },
        )
        produced = dict(zip(outputs[1:], result[1:], strict=True))
        states = {
            name: produced.get(f"new_{name}", value) for name, value in states.items()
        }
        position += commit
        chunk += CHUNK_GROWTH
        audio = np.asarray(result[0], dtype=np.float32).reshape(-1)
        if audio.size:
            yield audio


def _read_assets(
    vocab_path: Path, voice_path: Path
) -> tuple[dict[str, int], np.ndarray]:
    for path in (vocab_path, voice_path):
        if not path.exists():
            raise ProviderUnavailableError(f"Missing Chotu-TTS file {path}")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if "ɗ" not in vocab:
        raise ProviderUnavailableError(
            f"{vocab_path} is not a Vietnamese Chotu-TTS vocabulary"
        )
    voice = np.fromfile(voice_path, dtype=np.float32)
    if voice.size != VOICE_DIM:
        raise ProviderUnavailableError(
            f"{voice_path} has {voice.size} values; a Chotu voice has {VOICE_DIM}"
        )
    return {str(k): int(v) for k, v in vocab.items()}, voice.reshape(1, VOICE_DIM)


def _create_session(model: Path | bytes, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    if isinstance(model, bytes):
        # It warns that the prosody inputs are not constants, which is the point.
        options.log_severity_level = 3
    return ort.InferenceSession(
        model if isinstance(model, bytes) else str(model),
        options,
        providers=["CPUExecutionProvider"],
    )


def _to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
