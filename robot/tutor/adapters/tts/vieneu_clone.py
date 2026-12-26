"""Optional cloned-voice TTS through VieNeu-TTS v3 (ONNX Runtime, CPU, no PyTorch).

One enrolled voice speaks both English and Vietnamese. The voice comes from a
profile made once by ``scripts/enroll_voice.py``: a speaker embedding and
reference codes, never the recording itself. The ``vieneu`` package is
optional (``requirements-voice-clone.txt``) and imported only when the engine
loads.

- ``v3nano``: 24 kHz, ~0.4 GB RSS, sentence-level output. Fits the 2 GB edge
  device; Vietnamese is strong, English is read with a Vietnamese accent.
- ``v3turbo``: 48 kHz, ~1.1-1.4 GB RSS, frame-level streaming and good
  English. For boards with at least 4 GB of RAM.

Turbo's ONNX graphs keep their weights in separate ``.data`` files. Recent
``huggingface_hub`` caches store each file in its own blob folder, and
onnxruntime older than 1.32 refuses an ``.onnx`` whose ``.data`` lives in
another real folder. When that happens the files are hard-linked (or copied)
into one folder next to the Hugging Face cache and the model loads from there.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import threading
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.native_memory import release_free_memory
from tutor.domain.speech_text import clean_for_tts
from tutor.ports.errors import ProviderUnavailableError

PROFILE_FORMAT = "dora-voice-clone/1"
SAMPLE_RATES = {"v3nano": 24_000, "v3turbo": 48_000}

EXTERNAL_DATA_ERROR = "External data path validation failed"

_DONE = object()
_FETCH_PATCH_LOCK = threading.Lock()

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    mode: str
    speaker_emb: np.ndarray
    codes: np.ndarray

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATES[self.mode]

    def engine_voice(self) -> dict[str, np.ndarray]:
        """The preset layout VieNeu accepts as ``voice=``."""
        if self.mode == "v3nano":
            return {"speaker_emb": self.speaker_emb, "style": self.codes}
        return {"speaker_emb": self.speaker_emb, "codes": self.codes}


def load_voice_profile(path: Path) -> VoiceProfile:
    if not path.exists():
        raise ProviderUnavailableError(
            f"Missing cloned-voice profile {path}; run robot/scripts/enroll_voice.py first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != PROFILE_FORMAT:
        raise ValueError(f"{path} is not a {PROFILE_FORMAT} voice profile.")
    mode = data.get("mode")
    if mode not in SAMPLE_RATES:
        raise ValueError(f"Unsupported VieNeu mode {mode!r} in {path}.")
    codes_dtype = np.float32 if mode == "v3nano" else np.int64
    return VoiceProfile(
        mode=mode,
        speaker_emb=np.asarray(data["speaker_emb"], dtype=np.float32),
        codes=np.asarray(data["codes"], dtype=codes_dtype),
    )


EngineFactory = Callable[[str, int, int], Any]


class VieneuCloneTTS:
    """Speak replies in an enrolled voice; same port as the Piper adapter."""

    def __init__(
        self,
        profile_path: Path,
        *,
        threads: int = 2,
        steps: int = 16,
        engine_factory: EngineFactory | None = None,
    ) -> None:
        self._profile_path = profile_path
        self._threads = threads
        self._steps = steps
        self._engine_factory = engine_factory or _create_engine
        self._profile: VoiceProfile | None = None
        self._engine: Any | None = None
        self._load_lock = threading.Lock()
        # VieNeu's CPU engine serves one synthesis at a time.
        self._inference_lock = threading.Lock()

    @property
    def name(self) -> str:
        try:
            mode = self._get_profile().mode
        except (OSError, ValueError, KeyError, ProviderUnavailableError):
            return "VieNeu-TTS (cloned voice, profile unavailable)"
        return f"VieNeu-TTS {mode} (cloned voice)"

    @property
    def sample_rate(self) -> int:
        return self._get_profile().sample_rate

    def warmup(self) -> None:
        self._get_engine()

    async def stream_pcm16(self, text: str) -> AsyncIterator[bytes]:
        text = clean_for_tts(text)
        if not text:
            return
        engine = self._engine or await asyncio.to_thread(self._get_engine)
        voice = self._get_profile().engine_voice()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[object] = asyncio.Queue()
        stop = threading.Event()

        def produce() -> None:
            try:
                with self._inference_lock:
                    chunks: Iterator[np.ndarray] = engine.infer_stream(
                        text, voice=voice
                    )
                    try:
                        for chunk in chunks:
                            if stop.is_set():
                                break
                            pcm = _to_pcm16(chunk)
                            if pcm:
                                loop.call_soon_threadsafe(queue.put_nowait, pcm)
                    finally:
                        close = getattr(chunks, "close", None)
                        if close is not None:
                            close()
            except Exception as exc:  # noqa: BLE001 - reported to the consumer
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ProviderUnavailableError(f"Cloned-voice TTS failed: {exc}"),
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _DONE)
                release_free_memory()

        worker = asyncio.create_task(asyncio.to_thread(produce))
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item  # type: ignore[misc] - only bytes remain
        finally:
            # Barge-in or stop-audio: the synthesis thread ends at its next chunk.
            stop.set()
            await asyncio.shield(worker)

    def _get_profile(self) -> VoiceProfile:
        if self._profile is None:
            self._profile = load_voice_profile(self._profile_path)
        return self._profile

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        with self._load_lock:
            if self._engine is None:
                profile = self._get_profile()
                self._engine = self._engine_factory(
                    profile.mode,
                    self._threads,
                    self._steps,
                )
        return self._engine


def _create_engine(mode: str, threads: int, steps: int) -> Any:
    try:
        from vieneu import Vieneu
    except ImportError as exc:
        raise ProviderUnavailableError(
            "TTS_ENGINE=vieneu_clone needs: pip install -r requirements-voice-clone.txt"
        ) from exc
    if mode == "v3turbo":
        return build_turbo_engine(
            Vieneu, threads, colocated_fetch=_colocated_turbo_fetch
        )
    return Vieneu(mode="v3nano", threads=threads, steps=steps)


def build_turbo_engine(
    vieneu: Callable[..., Any],
    threads: int,
    *,
    colocated_fetch: Callable[[], AbstractContextManager[None]],
) -> Any:
    """Load Turbo; retry from co-located files if onnxruntime rejects the cache."""

    def load() -> Any:
        # fp32: the int8 graph needs x86 VNNI and distorts on ARM CPUs.
        return vieneu(mode="v3turbo", backend="onnx", precision="fp32", threads=threads)

    try:
        return load()
    except Exception as exc:
        if EXTERNAL_DATA_ERROR not in str(exc):
            raise
    logger.warning(
        "onnxruntime rejected the Hugging Face cache layout for VieNeu Turbo; "
        "loading from co-located model files instead"
    )
    try:
        with colocated_fetch():
            return load()
    except Exception as exc:
        if EXTERNAL_DATA_ERROR not in str(exc):
            raise
        raise ProviderUnavailableError(
            "VieNeu Turbo cannot load its ONNX weights with this onnxruntime. "
            "Start the app from the project .venv (onnxruntime>=1.32), or "
            "upgrade onnxruntime in the Python that runs uvicorn."
        ) from exc


@contextmanager
def _colocated_turbo_fetch() -> Iterator[None]:
    """Point VieNeu Turbo's model fetch at folders where .onnx and .data sit together."""
    try:
        from huggingface_hub import constants
        from vieneu._v3_turbo_engine import onnx_runtime_lite
    except ImportError as exc:
        raise ProviderUnavailableError(
            "VieNeu Turbo model loader is unavailable"
        ) from exc

    engine_class = onnx_runtime_lite.OnnxV3LiteEngine
    original = engine_class.__dict__.get("_fetch")
    if not isinstance(original, staticmethod):
        raise ProviderUnavailableError(
            "This vieneu version changed its model loader; upgrade onnxruntime to >=1.32"
        )
    fetch = original.__func__
    root = Path(constants.HF_HUB_CACHE).parent / "dora-colocated"

    def colocated(repo: str, files: list[str], subfolder: str | None) -> Path:
        source = Path(fetch(repo, files, subfolder))
        return colocate_files(source, files, colocated_dir(root, repo, source))

    with _FETCH_PATCH_LOCK:
        engine_class._fetch = staticmethod(colocated)
        try:
            yield
        finally:
            engine_class._fetch = original


def colocated_dir(root: Path, repo: str, source: Path) -> Path:
    """One stable folder per repo snapshot, so a new snapshot never reuses old files."""
    snapshot = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:16]
    return root / repo.replace("/", "--") / snapshot


def colocate_files(source: Path, names: Iterable[str], target: Path) -> Path:
    """Hard-link (or copy) each cached file into ``target`` as a regular file."""
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        cached = source / name
        if not cached.exists():
            continue
        real = cached.resolve()
        destination = target / name
        if destination.exists() and (
            destination.samefile(real)
            or destination.stat().st_size == real.stat().st_size
        ):
            continue
        partial = target / f".{name}.partial"
        partial.unlink(missing_ok=True)
        try:
            os.link(real, partial)
        except OSError:
            shutil.copyfile(real, partial)
        os.replace(partial, destination)
    return target


def _to_pcm16(chunk: np.ndarray) -> bytes:
    samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()
