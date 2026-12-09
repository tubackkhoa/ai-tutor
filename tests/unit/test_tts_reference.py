import numpy as np

from tutor.adapters.tts.reference import prepare_reference_audio


def test_prepare_reference_trims_silence_and_normalizes_peak() -> None:
    sample_rate = 1_000
    silence = np.zeros(sample_rate, dtype=np.float32)
    speech = np.full(sample_rate * 2, 0.1, dtype=np.float32)
    audio = np.concatenate([silence, speech, silence])

    prepared = prepare_reference_audio(
        audio,
        sample_rate,
        max_seconds=3,
    )

    assert 2_400 <= prepared.size <= 2_600
    assert np.isclose(np.max(np.abs(prepared)), 0.9)


def test_prepare_reference_bounds_duration_and_handles_invalid_samples() -> None:
    audio = np.array([0.2, np.nan, np.inf, -0.2], dtype=np.float32)

    prepared = prepare_reference_audio(
        audio,
        2,
        max_seconds=1,
    )

    assert prepared.size == 2
    assert np.isfinite(prepared).all()
