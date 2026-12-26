import numpy as np
import pytest

from body.audio.echo import (
    BLOCK,
    LEARNING_S,
    EchoCanceller,
    EchoFilter,
    PlayedSound,
)
from body.interruption import heard_part, is_own_echo, is_stop_request


def noise(seconds: float, rate: int, seed: int = 1) -> np.ndarray:
    """Something like a voice: noise that comes and goes, below 4 kHz."""
    count = int(seconds * rate)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(count))
    spectrum[np.fft.rfftfreq(count, 1 / rate) > 4000] = 0
    swell = 0.6 + 0.4 * np.sin(np.arange(count) / rate * 2 * np.pi * 3)
    sound = np.fft.irfft(spectrum, count) * swell
    return sound / np.abs(sound).max() * 0.5


@pytest.mark.parametrize("rate", [16_000, 22_050, 24_000])
def test_what_was_played_is_found_by_its_time(rate: int) -> None:
    played = PlayedSound()
    played.restart(rate)
    tone = np.sin(2 * np.pi * 440 * np.arange(rate) / rate) * 16_000
    trembling = np.random.default_rng(0).normal(0, 0.0005, 100)
    block = rate // 100
    for i in range(100):
        part = tone[i * block : (i + 1) * block].astype(np.int16)
        played.write(part, 50 + i * block / rate + trembling[i])
    read = np.concatenate([played.read(50.3 + i * 0.01, 160) for i in range(40)])
    times = 0.3 + np.arange(6400) / 16_000
    wanted = np.sin(2 * np.pi * 440 * times) * 16_000 / 32768
    # The times tremble, so a small shift is fine; the loudness is not to change.
    assert np.corrcoef(read, wanted)[0, 1] > 0.97
    assert np.std(read) == pytest.approx(np.std(wanted), rel=0.03)
    assert not played.read(40.0, 160).any() and not played.read(60.0, 160).any()


# The second sound card tells only 10 ms in advance what will be heard.
@pytest.mark.parametrize("ahead", [0.05, 0.01])
def test_dora_is_removed_and_a_quiet_room_left_alone(ahead: float) -> None:
    rate, seconds = 24_000, 6
    voice = noise(seconds, rate)
    played = PlayedSound()
    played.restart(rate)
    canceller = EchoCanceller(played)
    # The same sound at the microphone: 5 ms later and quieter.
    at_16k = np.interp(
        np.arange(seconds * 16_000) / 16_000, np.arange(len(voice)) / rate, voice
    )
    echo = np.concatenate((np.zeros(80), at_16k[:-80])).astype(np.float32) * 0.4
    left, strict, sent = [], [], 0
    person = noise(seconds, 16_000, seed=2).astype(np.float32) * 0.2
    person[: 5 * 16_000] = 0
    stood_out = []
    for i in range(len(echo) // 512):
        while sent * 240 < len(voice) and sent / 100 < (i + 1) * 0.032 + ahead:
            part = voice[sent * 240 : (sent + 1) * 240] * 32767
            played.write(part.astype(np.int16), 10 + sent / 100)
            sent += 1
        part = slice(i * 512, (i + 1) * 512)
        heard = canceller.clean(echo[part] + person[part], 10 + i * 0.032)
        assert canceller.is_ready == (i * 0.032 > LEARNING_S - 0.04)
        left.append(heard.sound)
        strict.append(heard.strict)
        stood_out.append(heard.stands_out)
    alone, together = slice(4 * 16_000, 5 * 16_000), slice(5 * 16_000, 95_000)
    left, strict = np.concatenate(left), np.concatenate(strict)
    assert np.std(left[alone]) < 0.1 * np.std(echo[alone])
    assert np.std(strict[alone]) < 0.03 * np.std(echo[alone])
    assert not any(stood_out[125:156]) and np.mean(stood_out[158:]) > 0.8
    # The person is heard as they are.
    assert np.corrcoef(left[together], person[together])[0, 1] > 0.95
    # With nothing playing every sample comes through untouched.
    for i in range(40):
        part = slice(80_000 + i * 200, 80_000 + i * 200 + 512)
        heard = canceller.clean(person[part], 70 + i * 0.032)
    assert np.array_equal(heard.sound, person[part])


def test_a_moved_loudspeaker_is_learned_anew() -> None:
    voice = noise(8, 16_000)
    filter_ = EchoFilter()
    moved = np.concatenate((np.zeros(900), voice[:-900]))
    heard = np.where(np.arange(len(voice)) < 64_000, voice, -moved) * 0.5
    left = [
        filter_.remove(heard[i : i + BLOCK], voice[i : i + BLOCK])[0]
        for i in range(0, len(voice), BLOCK)
    ]
    left = np.concatenate(left)
    for end in (64_000, 128_000):
        last = slice(end - 16_000, end)
        assert np.std(left[last]) < 0.15 * np.std(heard[last])


@pytest.mark.parametrize(
    "text",
    [
        "Dừng.", "Thôi!", "Im đi", "Dừng lại đi.", "Thôi, dừng lại đi", "thôi thôi",
        "DORA ơi, dừng lại", "Im lặng đi DORA", "Đừng nói nữa", "Thôi được rồi.",
        "Trật tự", "Stop", "Rừng.", "Du\u031b\u0300ng",
    ],
)  # fmt: skip
def test_only_asking_for_silence(text: str) -> None:
    assert is_stop_request(text)


@pytest.mark.parametrize(
    "text",
    [
        "", "DORA ơi", "Dừng xe lại", "Thôi kể chuyện khác đi", "Dừng lại là gì",
        "Đừng nói với mẹ nhé", "Đừng nói nữa, kể chuyện con mèo đi", "Không",
        "Con không thích, thôi", "Rừng có con gì", "Stop the car",
    ],
)  # fmt: skip
def test_more_than_asking_for_silence(text: str) -> None:
    assert not is_stop_request(text)


def test_her_own_words_are_known() -> None:
    reply = "Cá voi xanh là loài vật lớn nhất trên trái đất, dài tới ba mươi mét."
    assert is_own_echo("loài vật lớn nhất trái đất", reply)
    assert is_own_echo("là loài vật nhất trên trái đất", reply)
    for words in ("trái đất", "", "thế con nào nhỏ nhất", "ba mươi mét là bao nhiêu"):
        assert not is_own_echo(words, reply)


def test_only_what_was_heard_counts_as_said() -> None:
    def heard(seconds: float, total: float = 2, complete: bool = True) -> str:
        return heard_part(
            "Một hai ba bốn năm",
            heard_seconds=seconds,
            total_seconds=total,
            complete=complete,
        )

    assert heard(0) == "" and heard(1) == "Một hai" and heard(2) == "Một hai ba bốn năm"
    # More sound is still to come, so the text may be far ahead of it.
    assert heard(0.4, total=0.5, complete=False) == "Một hai"
