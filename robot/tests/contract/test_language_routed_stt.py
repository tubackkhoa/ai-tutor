import asyncio
import wave
from pathlib import Path

import pytest

from tutor.adapters.stt.routed import LanguageRoutedSTT
from tutor.adapters.stt.whisper_language_id import (
    DEFAULT_LANGUAGE_POOLS,
    WhisperLanguageIdentifier,
    pool_supported_languages,
)
from tutor.ports.language_id import LanguageIdentification


def _write_wav(path: Path, samples: int = 160) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * samples)


class FakeIdentifier:
    def __init__(self, language: str, confidence: float = 0.9) -> None:
        self.result = LanguageIdentification(language, confidence)
        self.calls = 0
        self.warmed_up = False

    def warmup(self) -> None:
        self.warmed_up = True

    async def identify(self, wav_path: Path) -> LanguageIdentification:
        self.calls += 1
        return self.result


class FakeSTT:
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript
        self.calls = 0

    def warmup(self) -> None:
        pass

    async def transcribe(self, wav_path: Path) -> str:
        self.calls += 1
        return self.transcript


def test_language_identifier_routes_english_and_vietnamese(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)

    for language, expected in (("en", "Hello."), ("vi", "Xin chào.")):
        identifier = FakeIdentifier(language)
        english = FakeSTT("Hello.")
        vietnamese = FakeSTT("Xin chào.")
        routed = LanguageRoutedSTT(
            identifier=identifier,
            providers={"en": english, "vi": vietnamese},
        )

        assert asyncio.run(routed.transcribe(wav_path)) == expected
        assert english.calls == (1 if language == "en" else 0)
        assert vietnamese.calls == (1 if language == "vi" else 0)


def test_unsure_or_unsupported_language_uses_fallback_engine(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)

    for fallback, result in (
        ("en", LanguageIdentification("th", 0.99)),
        ("en", LanguageIdentification("vi", 0.49)),
        ("vi", LanguageIdentification("en", 0.49)),
    ):
        english = FakeSTT("Hello.")
        vietnamese = FakeSTT("Xin chào.")
        routed = LanguageRoutedSTT(
            identifier=FakeIdentifier(result.language, result.confidence),
            providers={"en": english, "vi": vietnamese},
            min_confidence=0.55,
            fallback_language=fallback,
        )

        expected = "Hello." if fallback == "en" else "Xin chào."
        assert asyncio.run(routed.transcribe(wav_path)) == expected
        assert english.calls == (1 if fallback == "en" else 0)
        assert vietnamese.calls == (1 if fallback == "vi" else 0)


def test_fallback_language_needs_a_provider() -> None:
    with pytest.raises(ValueError):
        LanguageRoutedSTT(
            identifier=FakeIdentifier("en"),
            providers={"en": FakeSTT("Hello.")},
            fallback_language="vi",
        )


@pytest.mark.parametrize(
    ("label", "probabilities", "expected"),
    [
        # Real Whisper Tiny outputs measured on short clips.
        ("en", [("en", 0.43), ("ms", 0.23), ("hi", 0.14)], "en"),  # "What is this?"
        ("zh", [("zh", 0.96), ("vi", 0.02), ("en", 0.00)], "vi"),  # "Xin chào DORA"
        ("zh", [("zh", 0.16), ("ja", 0.13), ("ko", 0.12), ("en", 0.10)], "vi"),
        ("vi", [("vi", 0.18), ("th", 0.15), ("de", 0.12), ("en", 0.01)], "vi"),
    ],
)
def test_pooling_compares_only_supported_languages(
    label: str,
    probabilities: list[tuple[str, float]],
    expected: str,
) -> None:
    result = pool_supported_languages(
        label, probabilities[0][1], probabilities, DEFAULT_LANGUAGE_POOLS
    )

    assert result.language == expected
    assert result.confidence >= 0.55


def test_pooling_without_supported_evidence_is_unsure() -> None:
    result = pool_supported_languages(
        "fr", 0.97, [("fr", 0.97), ("de", 0.02)], DEFAULT_LANGUAGE_POOLS
    )

    assert result.confidence == 0.0


def test_identifier_warmup_does_not_load_both_stt_models(
    tmp_path: Path,
) -> None:
    identifier = FakeIdentifier("en")
    routed = LanguageRoutedSTT(
        identifier=identifier,
        providers={
            "en": FakeSTT("Hello."),
            "vi": FakeSTT("Xin chào."),
        },
    )

    routed.warmup()

    assert identifier.warmed_up is True


def test_whisper_language_identifier_delegates_to_tiny_model(
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    class FakeModel:
        def detect_language(self, audio, **options):
            captured["shape"] = audio.shape
            captured["options"] = options
            return "vi", 0.91, [("vi", 0.91), ("en", 0.04)]

    def factory(path: Path, device: str, compute_type: str):
        captured["model"] = (path, device, compute_type)
        return FakeModel()

    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    model_path = tmp_path / "tiny"
    model_path.mkdir()
    adapter = WhisperLanguageIdentifier(
        model_path,
        compute_type="int8",
        model_factory=factory,
    )

    result = asyncio.run(adapter.identify(wav_path))

    assert result.language == "vi"
    assert result.confidence == pytest.approx(0.91 / 0.95)
    assert captured["shape"] == (160,)
    assert captured["options"] == {"vad_filter": False}
    assert captured["model"] == (model_path, "cpu", "int8")


class FakeScoredSTT(FakeSTT):
    async def transcribe_scored(self, wav_path: Path):
        from tutor.ports.stt import ScoredTranscript

        self.calls += 1
        return ScoredTranscript(self.transcript, confidence=-0.2)


def test_scored_transcript_carries_routed_language_and_scores(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    router = LanguageRoutedSTT(
        identifier=FakeIdentifier("vi", 0.8),
        providers={"en": FakeSTT("hello"), "vi": FakeScoredSTT("xin chào")},
    )

    result = asyncio.run(router.transcribe_scored(wav_path))

    assert (result.text, result.language) == ("xin chào", "vi")
    assert (result.confidence, result.language_confidence) == (-0.2, 0.8)


def test_scored_transcript_from_an_unscored_engine_has_no_confidence(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    router = LanguageRoutedSTT(
        identifier=FakeIdentifier("en", 0.9),
        providers={"en": FakeSTT("hello")},
    )

    result = asyncio.run(router.transcribe_scored(wav_path))

    assert (result.text, result.language, result.confidence) == ("hello", "en", None)


class WarmupCountingSTT(FakeSTT):
    def __init__(self, transcript: str) -> None:
        super().__init__(transcript)
        self.warmups = 0

    def warmup(self) -> None:
        self.warmups += 1


@pytest.mark.parametrize("preload, expected_warmups", [(False, 0), (True, 1)])
def test_warmup_preloads_stt_engines_only_when_asked(
    preload: bool, expected_warmups: int
) -> None:
    identifier = FakeIdentifier("en")
    english = WarmupCountingSTT("Hello.")
    vietnamese = WarmupCountingSTT("Xin chào.")
    routed = LanguageRoutedSTT(
        identifier=identifier,
        providers={"en": english, "vi": vietnamese},
        preload=preload,
    )

    routed.warmup()

    assert identifier.warmed_up
    assert (english.warmups, vietnamese.warmups) == (
        expected_warmups,
        expected_warmups,
    )
