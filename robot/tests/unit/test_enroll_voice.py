from __future__ import annotations

import numpy as np
import pytest

from scripts.enroll_voice import (
    MAX_PAUSE_SECONDS,
    change_tempo,
    compact_speech,
    normalize_level,
    parse_segments,
    reference_clip,
)

RATE = 16_000


def _tone(seconds: float, level: float = 0.05) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def test_parse_segments_reads_start_end_pairs() -> None:
    assert parse_segments("0-6.4, 14.1-16.1") == [(0.0, 6.4), (14.1, 16.1)]
    for bad in ("5", "6-2", "a-b"):
        with pytest.raises(ValueError, match="Bad segment"):
            parse_segments(bad)


def test_compact_speech_shortens_pauses_and_drops_clipped_frames() -> None:
    audio = np.concatenate(
        [_tone(1.0), _silence(2.0), _tone(1.0), np.full(RATE // 2, 1.0, np.float32)]
    )

    speech = compact_speech(audio, RATE)

    # 2 s of tone kept, the 2 s pause cut to MAX_PAUSE_SECONDS, clipping dropped.
    assert len(speech) / RATE == pytest.approx(2.0 + MAX_PAUSE_SECONDS, abs=0.05)
    assert np.abs(speech).max() < 0.99


def test_normalize_level_lifts_quiet_speech_without_clipping() -> None:
    louder = normalize_level(_tone(1.0, level=0.005))
    rms_dbfs = 20 * np.log10(np.sqrt(np.mean(louder**2)))
    assert rms_dbfs == pytest.approx(-20.0, abs=0.5)
    assert np.abs(louder).max() <= 0.98


def test_reference_clip_keeps_only_chosen_segments() -> None:
    owner, other = _tone(2.0), _tone(2.0, level=0.2)
    audio = np.concatenate([owner, other, owner])

    clip = reference_clip(
        audio, RATE, start=None, seconds=8.0, segments=[(0.0, 2.0), (4.0, 6.0)]
    )

    # Two 2 s parts plus short gaps; the other voice (2-4 s) is left out.
    assert len(clip) / RATE == pytest.approx(4.0 + 2 * MAX_PAUSE_SECONDS, abs=0.05)


def test_reference_clip_replaces_cut_pauses_with_later_speech() -> None:
    audio = np.concatenate([_tone(2.0), _silence(4.0), _tone(4.0)])

    clip = reference_clip(audio, RATE, start=None, seconds=5.0)

    assert len(clip) / RATE == pytest.approx(5.0, abs=0.05)


def test_reference_clip_rejects_too_little_speech() -> None:
    audio = np.concatenate([_tone(1.5), _silence(5.0)])
    with pytest.raises(ValueError, match="at least 3 s"):
        reference_clip(audio, RATE, start=None, seconds=8.0)


def test_change_tempo_shortens_speech_and_keeps_pitch() -> None:
    tone = _tone(2.0)

    faster = change_tempo(tone, RATE, 1.3)

    assert len(faster) / RATE == pytest.approx(2.0 / 1.3, abs=0.05)
    spectrum = np.abs(np.fft.rfft(faster[RATE // 4 : RATE]))
    peak_hz = np.argmax(spectrum) * RATE / (RATE - RATE // 4)
    assert peak_hz == pytest.approx(220, abs=5)
    assert change_tempo(tone, RATE, 1.0) is tone


def test_reference_clip_fits_more_speech_when_sped_up() -> None:
    audio = _tone(12.0)

    clip = reference_clip(audio, RATE, start=None, seconds=8.0, tempo=1.3)
    unchanged = reference_clip(_tone(6.0), RATE, start=None, seconds=8.0, tempo=1.3)

    # 12 s of speech becomes 9.2 s, capped at 8 s; 6 s becomes 4.6 s.
    assert len(clip) / RATE == pytest.approx(8.0, abs=0.05)
    assert len(unchanged) / RATE == pytest.approx(6.0 / 1.3, abs=0.05)
