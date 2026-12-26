from pathlib import Path

import pytest

from tutor import config
from tutor.config import Settings

ROOT = Path(__file__).parents[3]


@pytest.mark.parametrize("cpus, expected", [(1, 1), (2, 2), (16, 4)])
def test_lid_threads_default_to_available_cpus_capped_at_four(
    monkeypatch: pytest.MonkeyPatch, cpus: int, expected: int
) -> None:
    monkeypatch.setattr(config, "available_cpus", lambda: cpus)

    assert Settings.from_env(root=ROOT, env={}).lid_threads == expected


def test_explicit_lid_threads_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "available_cpus", lambda: 2)

    settings = Settings.from_env(root=ROOT, env={"LID_THREADS": "3"})

    assert settings.lid_threads == 3


def test_sherpa_threads_never_exceed_available_cpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "available_cpus", lambda: 2)

    settings = Settings.from_env(root=ROOT, env={"SHERPA_NUM_THREADS": "4"})

    assert settings.sherpa_num_threads == 2


def test_stt_preload_is_off_by_default_and_configurable() -> None:
    assert Settings.from_env(root=ROOT, env={}).stt_preload is False
    assert Settings.from_env(root=ROOT, env={"STT_PRELOAD": "true"}).stt_preload


def test_available_cpus_is_at_least_one() -> None:
    assert config.available_cpus() >= 1


def test_release_free_memory_is_safe_on_any_platform() -> None:
    from tutor.adapters.native_memory import release_free_memory

    release_free_memory()
    release_free_memory()
