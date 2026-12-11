import asyncio
import wave
from pathlib import Path

from tutor.adapters.stt.routed import LanguageRoutedSTT
from tutor.adapters.stt.whisper_language_id import WhisperLanguageIdentifier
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


def test_unsupported_or_low_confidence_language_does_nothing(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)

    for result in (
        LanguageIdentification("th", 0.99),
        LanguageIdentification("en", 0.49),
    ):
        identifier = FakeIdentifier(result.language, result.confidence)
        english = FakeSTT("Hello.")
        vietnamese = FakeSTT("Xin chào.")
        routed = LanguageRoutedSTT(
            identifier=identifier,
            providers={"en": english, "vi": vietnamese},
            min_confidence=0.55,
        )

        assert asyncio.run(routed.transcribe(wav_path)) == ""
        assert english.calls == 0
        assert vietnamese.calls == 0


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

    assert result == LanguageIdentification("vi", 0.91)
    assert captured["shape"] == (160,)
    assert captured["options"] == {"vad_filter": False}
    assert captured["model"] == (model_path, "cpu", "int8")
