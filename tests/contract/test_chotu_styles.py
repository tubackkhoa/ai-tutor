import asyncio
from pathlib import Path

import numpy as np
import pytest

from tests.contract.test_chotu_onnx_adapter import _assets, _collect, _FakeSession, _tts
from tutor.adapters.tts.chotu_onnx import ChotuOnnxTTS
from tutor.adapters.tts.chotu_styles import (
    CONTROLS,
    LOG_DURATION_BIAS,
    LOG_F0_MEAN,
    LOG_F0_STD,
    apply_gain,
    feeds_for,
    with_controls,
)
from tutor.ports.tts import VoiceStyle

MODELS = Path(__file__).parents[2] / "models/chotu"
STORED = {LOG_F0_MEAN: 4.95, LOG_F0_STD: 0.33, LOG_DURATION_BIAS: 1.09}
TEXT = "Chào bạn nhỏ, hôm nay mình cùng đi tìm kho báu nhé!"


def _tensor(name: str, value: float) -> bytes:
    raw = np.array(value, "<f4").tobytes()
    return b"\x10\x01\x42" + bytes([len(name)]) + name.encode() + b"\x4a\x04" + raw


def _model_bytes() -> bytes:
    return b"onnx" + b"".join(_tensor(name, STORED[name]) for name in CONTROLS)


def test_the_stored_constants_are_read_and_declared_as_inputs() -> None:
    styled = with_controls(_model_bytes())

    assert styled is not None
    model, stored = styled
    assert stored == pytest.approx(STORED)
    assert model.startswith(_model_bytes())
    added = model[len(_model_bytes()) :]
    assert all(name.encode() in added for name in CONTROLS)


def test_a_graph_without_the_constants_is_left_alone() -> None:
    assert with_controls(b"onnx") is None
    assert with_controls(b"onnx" + _tensor(LOG_F0_MEAN, 4.95)) is None


def test_styles_move_pitch_and_speed_the_right_way() -> None:
    assert feeds_for(VoiceStyle.NORMAL, STORED) == {}
    excited = feeds_for(VoiceStyle.EXCITED, STORED)
    serious = feeds_for(VoiceStyle.SERIOUS, STORED)
    assert excited[LOG_F0_STD] > STORED[LOG_F0_STD] > serious[LOG_F0_STD]
    # A smaller log duration is a shorter phoneme.
    assert excited[LOG_DURATION_BIAS] < STORED[LOG_DURATION_BIAS]
    assert serious[LOG_DURATION_BIAS] > STORED[LOG_DURATION_BIAS]


def test_louder_speech_never_clips_and_normal_is_untouched() -> None:
    audio = np.linspace(-1, 1, 2001, dtype=np.float32)
    assert apply_gain(audio, VoiceStyle.NORMAL) is audio
    loud = apply_gain(audio, VoiceStyle.EXCITED)
    assert np.abs(loud).max() < 1
    assert np.all(np.diff(loud) >= 0) and np.diff(loud).max() < 0.002


def test_a_model_without_the_constants_keeps_speaking(tmp_path: Path) -> None:
    session = _FakeSession()
    tts = _tts(tmp_path, session, styles=True)

    chunks = asyncio.run(_collect(tts, "Xin chào bạn."))

    assert chunks and not tts.speaks_styles
    assert not set(CONTROLS) & set(session.calls[0])


def test_a_styled_graph_that_does_not_load_falls_back(tmp_path: Path) -> None:
    session = _FakeSession()

    def factory(model: Path | bytes, _threads: int) -> _FakeSession:
        if model != model_path:
            raise ValueError("bad graph")
        return session

    model_path = _assets(tmp_path)
    model_path.write_bytes(_model_bytes())
    tts = ChotuOnnxTTS(
        model_path,
        tmp_path / "vn_clone.bin",
        styles=True,
        session_factory=factory,
        vietnamese=lambda text: "abab",
    )

    assert asyncio.run(_collect(tts, "Xin chào bạn."))
    assert not tts.speaks_styles


def _real(styles: bool) -> ChotuOnnxTTS:
    pytest.importorskip("uccharan")
    pytest.importorskip("onnxruntime")
    if not (MODELS / "chotu_vi_int8.onnx").exists():
        pytest.skip("Chotu model not installed")
    return ChotuOnnxTTS(
        MODELS / "chotu_vi_int8.onnx", MODELS / "vn_clone.bin", styles=styles
    )


def _say(tts: ChotuOnnxTTS, style: VoiceStyle) -> np.ndarray:
    async def collect() -> bytes:
        return b"".join([c async for c in tts.stream_pcm16(TEXT, style=style)])

    return np.frombuffer(asyncio.run(collect()), "<i2")


def test_the_normal_voice_is_the_same_to_the_last_bit() -> None:
    plain, styled = _real(False), _real(True)

    assert np.array_equal(
        _say(plain, VoiceStyle.NORMAL), _say(styled, VoiceStyle.NORMAL)
    )
    assert styled.speaks_styles
    # Switched off, a style changes nothing.
    assert np.array_equal(
        _say(plain, VoiceStyle.EXCITED), _say(plain, VoiceStyle.NORMAL)
    )


def test_real_styles_change_length_and_loudness() -> None:
    tts = _real(True)
    normal = _say(tts, VoiceStyle.NORMAL)
    excited = _say(tts, VoiceStyle.EXCITED)
    gentle = _say(tts, VoiceStyle.GENTLE)

    assert len(excited) < len(normal) < len(gentle)
    level = [np.sqrt(np.mean(a.astype(float) ** 2)) for a in (excited, normal, gentle)]
    assert level == sorted(level, reverse=True)
    # A style leaves no state behind for the next sentence.
    assert np.array_equal(_say(tts, VoiceStyle.NORMAL), normal)
