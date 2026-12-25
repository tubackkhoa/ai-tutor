import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from tutor.adapters.tts.chotu_onnx import (
    CHUNK_GROWTH,
    FIRST_CHUNK,
    LOOKAHEAD,
    ChotuOnnxTTS,
    split_sentences,
    stream_chunks,
)
from tutor.ports.errors import ProviderUnavailableError


@dataclass
class _Meta:
    name: str
    shape: list[int | str]
    type: str = "tensor(float)"


@dataclass
class _FakeSession:
    """Streaming graph stand-in: one sample per committed phoneme, a step counter."""

    calls: list[dict[str, np.ndarray]] = field(default_factory=list)

    def get_inputs(self) -> list[_Meta]:
        return [
            _Meta("phoneme_chunk", [1, "C"], "tensor(int64)"),
            _Meta("voice_vec", [1, 224]),
            _Meta("commit_len", [1], "tensor(int64)"),
            _Meta("enc_pos", [1], "tensor(int64)"),
        ]

    def get_outputs(self) -> list[_Meta]:
        return [_Meta("audio_chunk", [1, "N"]), _Meta("new_enc_pos", [1])]

    def run(self, _names: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(feeds)
        commit = int(feeds["commit_len"][0])
        return [np.full((1, commit), 0.5, np.float32), feeds["enc_pos"] + 1]


def _assets(
    tmp_path: Path, *, vocab: dict[str, int] | None = None, dim: int = 224
) -> Path:
    model = tmp_path / "chotu.onnx"
    model.write_bytes(b"onnx")
    vocab = vocab or {"a": 1, "b": 2, "ɗ": 30, "e": 3}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    np.ones(dim, np.float32).tofile(tmp_path / "vn_clone.bin")
    return model


def _tts(tmp_path: Path, session: _FakeSession, **kwargs: object) -> ChotuOnnxTTS:
    model = _assets(tmp_path)
    return ChotuOnnxTTS(
        model,
        tmp_path / "vn_clone.bin",
        session_factory=lambda _path, _threads: session,
        vietnamese=lambda text: "ab" * len(text.split()),
        **kwargs,  # type: ignore[arg-type]
    )


async def _collect(tts: ChotuOnnxTTS, text: str) -> list[bytes]:
    return [chunk async for chunk in tts.stream_pcm16(text)]


def test_stream_chunks_grow_and_carry_state() -> None:
    session = _FakeSession()
    ids = list(range(30))

    audio = list(stream_chunks(session, ids, np.ones((1, 224), np.float32)))

    commits = [int(call["commit_len"][0]) for call in session.calls]
    assert commits == [FIRST_CHUNK, FIRST_CHUNK + CHUNK_GROWTH, 30 - 12]
    assert [len(call["phoneme_chunk"][0]) for call in session.calls] == [
        FIRST_CHUNK + LOOKAHEAD,
        FIRST_CHUNK + CHUNK_GROWTH + LOOKAHEAD,
        18,
    ]
    assert [int(call["enc_pos"][0]) for call in session.calls] == [0, 1, 2]
    assert sum(chunk.size for chunk in audio) == 30


def test_one_voice_speaks_every_sentence_as_pcm16(tmp_path: Path) -> None:
    session = _FakeSession()
    tts = _tts(tmp_path, session)

    chunks = asyncio.run(_collect(tts, "Xin chào bạn. **Hôm nay** thế nào?"))

    pcm = np.frombuffer(b"".join(chunks), dtype="<i2")
    assert tts.sample_rate == 24_000
    assert pcm.size > 0 and set(pcm.tolist()) == {16383}
    # One graph pass per sentence, each starting from fresh state.
    assert [int(call["enc_pos"][0]) for call in session.calls].count(0) == 2


def test_english_sentences_use_the_english_phonemizer(tmp_path: Path) -> None:
    spoken: list[str] = []
    tts = _tts(
        tmp_path,
        _FakeSession(),
        english=lambda text: spoken.append(text) or "e",
    )

    asyncio.run(
        _collect(tts, "Did you know an octopus has three hearts? Bạch tuộc có ba tim.")
    )

    assert spoken == ["Did you know an octopus has three hearts?"]


def test_text_without_speech_yields_nothing(tmp_path: Path) -> None:
    session = _FakeSession()

    assert asyncio.run(_collect(_tts(tmp_path, session), "  ... ")) == []
    assert session.calls == []


def test_split_sentences_keeps_spoken_pieces_only() -> None:
    assert split_sentences("Chào! ... Bạn khỏe không?\nỪ") == [
        "Chào!",
        "Bạn khỏe không?",
        "Ừ",
    ]


def test_missing_model_is_reported_on_warmup(tmp_path: Path) -> None:
    tts = ChotuOnnxTTS(tmp_path / "none.onnx", tmp_path / "vn_clone.bin")

    with pytest.raises(ProviderUnavailableError, match="Missing Chotu-TTS"):
        tts.warmup()


@pytest.mark.parametrize(
    ("vocab", "dim", "message"),
    [({"a": 1}, 224, "not a Vietnamese"), (None, 10, "has 10 values")],
)
def test_unusable_assets_are_rejected(
    tmp_path: Path, vocab: dict[str, int] | None, dim: int, message: str
) -> None:
    model = _assets(tmp_path, vocab=vocab, dim=dim)
    tts = ChotuOnnxTTS(
        model, tmp_path / "vn_clone.bin", session_factory=lambda *_: _FakeSession()
    )

    with pytest.raises(ProviderUnavailableError, match=message):
        tts.warmup()


def test_vietnamese_phonemes_carry_tones_and_english_words() -> None:
    pytest.importorskip("uccharan")
    from tutor.adapters.tts.chotu_g2p import is_english_word, phonemize_vietnamese

    phonemes = phonemize_vietnamese("Phi tiêu tiếng Anh là dart.")

    assert {"1", "5", "2"} <= set(phonemes)
    assert "ɑː" in phonemes or "ɑ" in phonemes  # "dart" read as English
    assert is_english_word("dart") and not is_english_word("tieu")


def test_real_model_speaks_when_installed() -> None:
    pytest.importorskip("uccharan")
    pytest.importorskip("onnxruntime")
    root = Path(__file__).parents[2] / "models/chotu"
    if not (root / "chotu_vi_int8.onnx").exists():
        pytest.skip("Chotu model not installed")
    tts = ChotuOnnxTTS(
        root / "chotu_vi_int8.onnx", root / "vn_clone.bin", english_accent="en-us"
    )

    pcm = b"".join(asyncio.run(_collect(tts, "Xin chào. Hello there!")))

    assert len(pcm) / 2 / tts.sample_rate > 1.0
