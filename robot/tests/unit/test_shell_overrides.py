import logging
from pathlib import Path

from tutor.config import shell_overrides, warn_shell_overrides


def _dotenv(tmp_path: Path) -> Path:
    path = tmp_path / ".env"
    path.write_text(
        "STT_ENGINE_EN=sherpa_parakeet\nSHERPA_NUM_THREADS=4\nLLM_API_KEY=new-secret\n"
    )
    return path


def test_lists_only_settings_the_shell_changes(tmp_path: Path) -> None:
    environ = {
        "STT_ENGINE_EN": "pipecat_whisper",
        "SHERPA_NUM_THREADS": "4",
        "HOME": "/home/child",
    }

    assert shell_overrides(_dotenv(tmp_path), environ) == ["STT_ENGINE_EN"]


def test_missing_dotenv_has_no_overrides(tmp_path: Path) -> None:
    assert shell_overrides(tmp_path / ".env", {"STT_ENGINE_EN": "x"}) == []


def test_warning_names_settings_without_values(tmp_path: Path, caplog) -> None:
    environ = {"STT_ENGINE_EN": "pipecat_whisper", "LLM_API_KEY": "old-secret"}

    with caplog.at_level(logging.WARNING, logger="tutor.config"):
        warn_shell_overrides(_dotenv(tmp_path), environ)

    assert "LLM_API_KEY, STT_ENGINE_EN" in caplog.text
    assert "secret" not in caplog.text
    assert "pipecat_whisper" not in caplog.text
