from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from tutor.adapters.tts.routed import LanguageRoutedTTS
from tutor.adapters.tts.vieneu_clone import (
    EXTERNAL_DATA_ERROR,
    PROFILE_FORMAT,
    VieneuCloneTTS,
    build_turbo_engine,
    colocate_files,
    colocated_dir,
    load_voice_profile,
)
from tutor.config import Settings
from tutor.ports.errors import ProviderUnavailableError
from tutor.runtime.providers import build_local_providers


def _profile(tmp_path: Path, mode: str = "v3nano") -> Path:
    path = tmp_path / "clone_profile.json"
    codes = [[0.1] * 4] * 3 if mode == "v3nano" else [[1, 2], [3, 4]]
    path.write_text(
        json.dumps(
            {
                "format": PROFILE_FORMAT,
                "mode": mode,
                "speaker_emb": [0.5, -0.5],
                "codes": codes,
            }
        )
    )
    return path


class FakeEngine:
    def __init__(self, chunks: list[np.ndarray]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, dict[str, np.ndarray]]] = []
        self.closed = False

    def infer_stream(self, text: str, voice: dict[str, np.ndarray]):
        self.calls.append((text, voice))
        try:
            yield from self.chunks
        finally:
            self.closed = True


def _collect(tts: VieneuCloneTTS, text: str) -> list[bytes]:
    async def run() -> list[bytes]:
        return [chunk async for chunk in tts.stream_pcm16(text)]

    return asyncio.run(run())


def test_profile_mode_sets_sample_rate_and_voice_layout(tmp_path: Path) -> None:
    nano = load_voice_profile(_profile(tmp_path, "v3nano"))
    assert nano.sample_rate == 24_000
    assert set(nano.engine_voice()) == {"speaker_emb", "style"}
    turbo = load_voice_profile(_profile(tmp_path, "v3turbo"))
    assert turbo.sample_rate == 48_000
    assert turbo.engine_voice()["codes"].dtype == np.int64


def test_streams_little_endian_pcm16_in_the_cloned_voice(tmp_path: Path) -> None:
    engine = FakeEngine([np.array([0.0, 0.5, -1.5], dtype=np.float32)])
    tts = VieneuCloneTTS(_profile(tmp_path), engine_factory=lambda *_: engine)

    chunks = _collect(tts, "**Xin chào!** Hello.")

    assert chunks == [np.array([0, 16383, -32767], dtype="<i2").tobytes()]
    text, voice = engine.calls[0]
    assert text == "Xin chào! Hello."  # Markdown is cleaned before speaking
    assert "style" in voice
    assert tts.sample_rate == 24_000
    assert tts.name == "VieNeu-TTS v3nano (cloned voice)"


def test_stopping_playback_closes_the_engine_stream(tmp_path: Path) -> None:
    engine = FakeEngine([np.ones(4, dtype=np.float32)] * 50)
    tts = VieneuCloneTTS(_profile(tmp_path), engine_factory=lambda *_: engine)

    async def first_chunk_only() -> None:
        stream = tts.stream_pcm16("A long reply.")
        async for _ in stream:
            break
        await stream.aclose()

    asyncio.run(first_chunk_only())
    assert engine.closed


def test_engine_errors_surface_as_provider_errors(tmp_path: Path) -> None:
    class Broken:
        def infer_stream(self, text, voice):
            raise RuntimeError("onnx failed")

    tts = VieneuCloneTTS(_profile(tmp_path), engine_factory=lambda *_: Broken())
    with pytest.raises(ProviderUnavailableError, match="onnx failed"):
        _collect(tts, "Hi.")


def test_missing_profile_is_reported_without_breaking_health(tmp_path: Path) -> None:
    tts = VieneuCloneTTS(tmp_path / "missing.json")
    assert "profile unavailable" in tts.name
    with pytest.raises(ProviderUnavailableError, match="enroll_voice"):
        tts.warmup()


def test_unusable_clone_config_keeps_piper(tmp_path: Path) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_ENGINE": "vieneu_clone",
            "SPOKEN_LANGUAGES": "en,vi",
            "TTS_CLONE_PROFILE": str(tmp_path / "missing.json"),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    providers = build_local_providers(settings)
    assert providers.tts.name.startswith("Pipecat Piper")


class _FakeVoice:
    def __init__(self, name: str, rate: int, samples: int = 2400) -> None:
        self.name = name
        self.sample_rate = rate
        self.samples = samples
        self.texts: list[str] = []
        self.warmed = False

    def warmup(self) -> None:
        self.warmed = True

    async def stream_pcm16(self, text: str):
        self.texts.append(text)
        yield np.full(self.samples, 1000, dtype="<i2").tobytes()


def test_routed_tts_speaks_vietnamese_in_clone_and_english_in_piper() -> None:
    from tutor.adapters.tts.routed import LanguageRoutedTTS

    clone = _FakeVoice("clone", 24_000)
    piper = _FakeVoice("piper", 22_050)
    tts = LanguageRoutedTTS(clone=clone, fallback=piper, clone_languages=["vi"])

    async def speak(text: str) -> bytes:
        return b"".join([chunk async for chunk in tts.stream_pcm16(text)])

    english = asyncio.run(speak("Let's build a rocket."))
    vietnamese = asyncio.run(speak("Mình cùng làm tên lửa nhé."))

    assert tts.sample_rate == 22_050
    assert piper.texts == ["Let's build a rocket."]
    assert clone.texts == ["Mình cùng làm tên lửa nhé."]
    assert len(english) == 2400 * 2
    # 2400 samples at 24 kHz become ~2205 samples at the shared 22.05 kHz rate.
    assert abs(len(vietnamese) // 2 - 2205) <= 2
    tts.warmup()
    assert clone.warmed and piper.warmed


def test_resampler_without_soxr_keeps_duration(monkeypatch) -> None:
    import builtins

    from tutor.adapters.tts.routed import PCM16Resampler

    real_import = builtins.__import__

    def no_soxr(name, *args, **kwargs):
        if name == "soxr":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_soxr)
    resampler = PCM16Resampler(24_000, 22_050)
    out = resampler.feed(np.zeros(2400, dtype="<i2").tobytes()) + resampler.flush()
    assert len(out) // 2 == 2205


def test_nano_profile_for_english_logs_a_clear_warning(tmp_path: Path, caplog) -> None:
    pytest.importorskip("vieneu")
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_ENGINE": "vieneu_clone",
            "SPOKEN_LANGUAGES": "en,vi",
            "TTS_CLONE_PROFILE": str(_profile(tmp_path, "v3nano")),
            "TTS_CLONE_LANGUAGES": "en",
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    with caplog.at_level("WARNING"):
        providers = build_local_providers(settings)
    assert "v3 Nano" in caplog.text and "--model v3turbo" in caplog.text
    assert "cloned voice" in providers.tts.name


@pytest.mark.parametrize(
    ("mode", "languages", "expected"),
    [
        ("v3turbo", "auto", ("en", "vi")),
        ("v3nano", "auto", ("vi",)),
        ("v3turbo", "vi", ("vi",)),
    ],
)
def test_clone_languages_follow_the_profile_model_unless_listed(
    tmp_path: Path, mode: str, languages: str, expected: tuple[str, ...]
) -> None:
    pytest.importorskip("vieneu")
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_ENGINE": "vieneu_clone",
            "SPOKEN_LANGUAGES": "en,vi",
            "TTS_CLONE_PROFILE": str(_profile(tmp_path, mode)),
            "TTS_CLONE_LANGUAGES": languages,
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    tts = build_local_providers(settings).tts
    if expected == ("en", "vi"):
        assert isinstance(tts, VieneuCloneTTS)
    else:
        assert isinstance(tts, LanguageRoutedTTS)
        assert f"for {'+'.join(expected)};" in tts.name


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", None), ("auto", None), ("AUTO", None), ("vi,en", ("en", "vi"))],
)
def test_clone_languages_setting_parses_auto_and_lists(
    value: str, expected: tuple[str, ...] | None
) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2], env={"TTS_CLONE_LANGUAGES": value}
    )
    assert settings.tts_clone_languages == expected


def test_clone_languages_setting_rejects_other_languages() -> None:
    with pytest.raises(ValueError, match="auto or list en and/or vi"):
        Settings.from_env(
            root=Path(__file__).parents[2], env={"TTS_CLONE_LANGUAGES": "fr"}
        )


def _hub_snapshot(tmp_path: Path) -> Path:
    """Mimic huggingface_hub shared blobs: each file's real copy in its own folder."""
    snapshot = tmp_path / "hub" / "snapshots" / "abc" / "onnx_update"
    snapshot.mkdir(parents=True)
    for folder, name, payload in (
        ("8b", "model.onnx", b"graph"),
        ("5c", "model.data", b"weights"),
    ):
        blob = tmp_path / "hub" / "blobs" / folder / name.replace(".", "_")
        blob.parent.mkdir(parents=True)
        blob.write_bytes(payload)
        (snapshot / name).symlink_to(blob)
    return snapshot


def test_colocate_files_puts_onnx_and_external_data_in_one_real_folder(
    tmp_path: Path,
) -> None:
    snapshot = _hub_snapshot(tmp_path)
    target = colocated_dir(tmp_path / "colocated", "org/model", snapshot)

    result = colocate_files(
        snapshot, ["model.onnx", "model.data", "optional.json"], target
    )

    graph, weights = result / "model.onnx", result / "model.data"
    assert not graph.is_symlink() and not weights.is_symlink()
    assert graph.resolve().parent == weights.resolve().parent == result.resolve()
    assert graph.read_bytes() == b"graph" and weights.read_bytes() == b"weights"
    assert not (result / "optional.json").exists()
    # A second load reuses the folder instead of linking again.
    assert colocate_files(snapshot, ["model.onnx", "model.data"], target) == result
    assert sorted(path.name for path in result.iterdir()) == [
        "model.data",
        "model.onnx",
    ]


def test_colocated_dir_is_stable_per_snapshot(tmp_path: Path) -> None:
    root = tmp_path / "colocated"
    first = colocated_dir(root, "org/model", Path("/hub/snapshots/a/onnx"))
    assert first == colocated_dir(root, "org/model", Path("/hub/snapshots/a/onnx"))
    assert first != colocated_dir(root, "org/model", Path("/hub/snapshots/b/onnx"))
    assert first.parent == root / "org--model"


class _TurboLoader:
    def __init__(self, failures: int, message: str = EXTERNAL_DATA_ERROR) -> None:
        self.failures = failures
        self.message = message
        self.calls: list[dict[str, object]] = []
        self.colocated_active = False
        self.colocated_calls = 0

    def __call__(self, **kwargs: object) -> str:
        self.calls.append({**kwargs, "colocated": self.colocated_active})
        if len(self.calls) <= self.failures:
            raise RuntimeError(f"[ONNXRuntimeError] : 1 : FAIL : {self.message} for x")
        return "engine"

    @contextmanager
    def colocated(self) -> Iterator[None]:
        self.colocated_calls += 1
        self.colocated_active = True
        try:
            yield
        finally:
            self.colocated_active = False


def test_turbo_loads_directly_when_onnxruntime_accepts_the_cache() -> None:
    loader = _TurboLoader(failures=0)

    assert build_turbo_engine(loader, 2, colocated_fetch=loader.colocated) == "engine"
    assert loader.colocated_calls == 0
    assert loader.calls == [
        {
            "mode": "v3turbo",
            "backend": "onnx",
            "precision": "fp32",
            "threads": 2,
            "colocated": False,
        }
    ]


def test_turbo_retries_from_colocated_files_on_external_data_error() -> None:
    loader = _TurboLoader(failures=1)

    assert build_turbo_engine(loader, 2, colocated_fetch=loader.colocated) == "engine"
    assert [call["colocated"] for call in loader.calls] == [False, True]


def test_turbo_reports_an_actionable_error_when_retry_also_fails() -> None:
    loader = _TurboLoader(failures=2)

    with pytest.raises(ProviderUnavailableError, match=r"\.venv"):
        build_turbo_engine(loader, 2, colocated_fetch=loader.colocated)


def test_turbo_does_not_retry_unrelated_load_errors() -> None:
    loader = _TurboLoader(failures=1, message="out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        build_turbo_engine(loader, 2, colocated_fetch=loader.colocated)
    assert loader.colocated_calls == 0
