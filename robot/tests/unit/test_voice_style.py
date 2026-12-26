import asyncio

from tests.fakes import FakeTTS
from tutor.adapters.tts.chotu_styles import PROSODY
from tutor.adapters.tts.routed import LanguageRoutedTTS
from tutor.application.canned_speech import CannedSpeech
from tutor.application.voice_style import STYLE_OF_EXPRESSION, style_for
from tutor.domain.expression import (
    EXPRESSION_IDS,
    FROM_SCREEN_EXPRESSION,
    SAFETY_EXPRESSIONS,
)
from tutor.ports.tts import VoiceStyle, speak


class StyledTTS(FakeTTS):
    speaks_styles = True

    def __init__(self) -> None:
        super().__init__()
        self.styles: list[tuple[str, VoiceStyle]] = []

    async def stream_pcm16(self, text: str, *, style: VoiceStyle = VoiceStyle.NORMAL):
        self.styles.append((text, style))
        async for chunk in super().stream_pcm16(text):
            yield chunk


async def _drain(stream) -> bytes:
    return b"".join([chunk async for chunk in stream])


def test_only_known_expressions_have_a_style_and_every_style_is_used() -> None:
    assert set(STYLE_OF_EXPRESSION) <= EXPRESSION_IDS
    assert {style_for(name) for name in EXPRESSION_IDS} == set(VoiceStyle)
    assert style_for("made_up") is VoiceStyle.NORMAL


def test_safety_and_care_are_never_cheerful() -> None:
    calm = {VoiceStyle.NORMAL, VoiceStyle.GENTLE, VoiceStyle.SERIOUS}
    assert {style_for(name) for name in SAFETY_EXPRESSIONS} <= calm
    assert style_for("empathetic") is VoiceStyle.GENTLE
    assert style_for(FROM_SCREEN_EXPRESSION["cautious"]) is VoiceStyle.SERIOUS
    assert style_for("obedient") is VoiceStyle.NORMAL


def test_no_style_sounds_tired_or_sad_or_like_someone_else() -> None:
    assert set(PROSODY) == set(VoiceStyle) - {VoiceStyle.NORMAL}
    for prosody in PROSODY.values():
        assert 0.85 <= prosody.speed <= 1.15
        assert abs(prosody.semitones) <= 3
        # Flatter would blur the tones and sound bored.
        assert 0.9 <= prosody.pitch_range <= 1.3
        assert abs(prosody.gain_db) <= 3
    gentle = PROSODY[VoiceStyle.GENTLE]
    assert gentle.semitones >= 0 and gentle.pitch_range >= 1


def test_an_engine_without_styles_is_called_as_before() -> None:
    plain, styled = FakeTTS(), StyledTTS()
    assert asyncio.run(_drain(speak(plain, "Chào", VoiceStyle.HAPPY)))
    asyncio.run(_drain(speak(styled, "Chào", VoiceStyle.HAPPY)))
    assert plain.texts == ["Chào"]
    assert styled.styles == [("Chào", VoiceStyle.HAPPY)]


def test_the_router_passes_the_style_to_the_voice_that_has_it() -> None:
    clone, piper = StyledTTS(), FakeTTS()
    routed = LanguageRoutedTTS(clone=clone, fallback=piper, clone_languages=("vi",))
    assert routed.speaks_styles
    asyncio.run(_drain(speak(routed, "Con mèo đang ngủ.", VoiceStyle.GENTLE)))
    asyncio.run(_drain(speak(routed, "The cat is asleep now.", VoiceStyle.GENTLE)))
    assert clone.styles == [("Con mèo đang ngủ.", VoiceStyle.GENTLE)]
    assert piper.texts == ["The cat is asleep now."]


def test_fixed_sentences_stay_calm_and_come_from_memory() -> None:
    async def scenario() -> list[tuple[str, VoiceStyle]]:
        tts = StyledTTS()
        speech = CannedSpeech(tts, ["Dạ!"])
        await speech.warmup()
        await _drain(speech.stream_pcm16("Dạ!", VoiceStyle.EXCITED))
        await _drain(speech.stream_pcm16("Chơi nào!", VoiceStyle.EXCITED))
        return tts.styles

    assert asyncio.run(scenario()) == [
        ("Dạ!", VoiceStyle.NORMAL),
        ("Chơi nào!", VoiceStyle.EXCITED),
    ]
