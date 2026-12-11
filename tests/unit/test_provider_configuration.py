from pathlib import Path

import pytest

from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.pipecat_whisper import PipecatWhisperSTT
from tutor.adapters.tts.pipecat_piper import PipecatPiperTTS
from tutor.config import Settings
from tutor.runtime.providers import build_local_providers


def test_edge_runtime_defaults_to_pipecat_whisper_and_piper() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={},
    )

    providers = build_local_providers(settings)

    assert settings.stt_model == (
        Path(__file__).parents[2] / "models/faster-whisper/large-v3"
    )
    assert settings.stt_compute_type == "float32"
    assert settings.default_language == "en"
    assert settings.stt_language == "auto"
    assert settings.tts_voice_en.name == "en_US-lessac-high.onnx"
    assert settings.tts_voice_vi.name == "vi_VN-vais1000-medium.onnx"
    assert isinstance(providers.stt, PipecatWhisperSTT)
    assert isinstance(providers.tts, PipecatPiperTTS)


def test_deepseek_flash_is_the_only_llm_backend() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            "DEEPSEEK_MODEL": "deepseek-flash",
            "DEEPSEEK_API_KEY": "secret",
        },
    )

    providers = build_local_providers(settings)

    assert settings.deepseek_model == "deepseek-flash"
    assert isinstance(providers.llm, OpenAICompatibleChatModel)
    assert isinstance(providers.vision, OpenAICompatibleVisionProvider)
    assert providers.vision.name == "deepseek-flash"


def test_non_deepseek_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="deepseek-flash"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"DEEPSEEK_MODEL": "qwen3.5:4b"},
        )


def test_stt_auto_english_and_vietnamese_are_supported() -> None:
    for language in ("auto", "en", "vi"):
        settings = Settings.from_env(
            root=Path(__file__).parents[2],
            env={"STT_LANGUAGE": language},
        )
        assert settings.stt_language == language


def test_unsupported_stt_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="STT_LANGUAGE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"STT_LANGUAGE": "th"},
        )


def test_stt_compute_type_is_validated() -> None:
    with pytest.raises(ValueError, match="STT_COMPUTE_TYPE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"STT_COMPUTE_TYPE": "float16"},
        )


def test_companion_default_language_supports_bilingual_mode() -> None:
    for configured, expected in (("auto", "en"), ("en", "en"), ("vi", "vi")):
        settings = Settings.from_env(
            root=Path(__file__).parents[2],
            env={"COMPANION_LANGUAGE": configured},
        )
        assert settings.default_language == expected
