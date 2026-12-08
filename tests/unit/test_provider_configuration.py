from pathlib import Path

import pytest

from tutor.adapters.llm.ollama import OllamaChatModel
from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.faster_whisper import FasterWhisperSTT
from tutor.adapters.stt.parakeet import ParakeetSTT
from tutor.adapters.stt.qwen3_asr import Qwen3ASR
from tutor.adapters.stt.whisper_mlx import MLXWhisperSTT
from tutor.adapters.tts.chatterbox_mlx import ChatterboxMLXTTS
from tutor.adapters.vision.ollama import OllamaVisionProvider
from tutor.config import Settings
from tutor.runtime import providers as runtime
from tutor.runtime.providers import build_local_providers


def test_deepseek_flash_openai_compatible_configuration() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "LLM_PROVIDER": "openai-compatible",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_MODEL": "deepseek-flash",
            "LLM_API_KEY": "secret",
            "VISION_PROVIDER": "ollama",
            "VISION_MODEL": "vision-model",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    assert settings.llm_provider == "openai_compatible"
    assert settings.llm_model == "deepseek-flash"
    assert settings.llm_api_key == "secret"
    assert settings.llm_thinking_mode == "auto"
    assert settings.vision_thinking_mode == "auto"
    assert settings.vision_base_url == "http://127.0.0.1:11434"
    providers = build_local_providers(settings)
    assert isinstance(providers.llm, OpenAICompatibleChatModel)
    assert isinstance(providers.vision, OllamaVisionProvider)


def test_ollama_remains_the_default_provider() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"VOICE_AUDIO": "voice/reference.wav"},
    )

    providers = build_local_providers(settings)

    assert settings.llm_provider == "ollama"
    assert settings.stt_model == "large-v3-turbo"
    assert settings.stt_device == "cpu"
    assert settings.stt_compute_type == "int8"
    assert settings.stt_hotwords == ("DORA",)
    assert isinstance(providers.llm, OllamaChatModel)
    assert isinstance(providers.vision, OllamaVisionProvider)
    assert isinstance(providers.stt, FasterWhisperSTT)


def test_legacy_parakeet_model_still_selects_its_adapter() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_MODEL": "mlx-community/parakeet-tdt-0.6b-v3",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.stt, ParakeetSTT)


def test_legacy_whisper_model_still_selects_its_adapter() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_MODEL": "mlx-community/whisper-large-v3-turbo",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.stt, MLXWhisperSTT)


def test_apple_qwen_model_selects_the_optional_mlx_adapter() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_MODEL": "mlx-community/Qwen3-ASR-0.6B-8bit",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.stt, Qwen3ASR)


def test_optional_mlx_stt_model_falls_back_to_portable_whisper(
    monkeypatch,
) -> None:
    monkeypatch.setattr(runtime, "_module_available", lambda name: False)
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_MODEL": "mlx-community/Qwen3-ASR-0.6B-8bit",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.stt, FasterWhisperSTT)


def test_mlx_tts_is_used_when_portable_chatterbox_is_unavailable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runtime,
        "_module_available",
        lambda name: name == "chatterbox.tts_turbo_mlx",
    )
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"VOICE_AUDIO": "voice/reference.wav"},
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.tts, ChatterboxMLXTTS)


def test_openai_compatible_vision_provider_selection() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "VISION_PROVIDER": "openai_compatible",
            "VISION_BASE_URL": "https://vision.example/v1",
            "VISION_MODEL": "vision-model",
            "VISION_API_KEY": "vision-secret",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.vision, OpenAICompatibleVisionProvider)


def test_deepseek_vision_model_auto_selects_compatible_provider() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "LLM_PROVIDER": "deepseek",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_API_KEY": "secret",
            "VISION_MODEL": "deepseek-flash",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    providers = build_local_providers(settings)

    assert settings.vision_provider == "openai_compatible"
    assert settings.vision_base_url == "https://api.deepseek.com"
    assert isinstance(providers.vision, OpenAICompatibleVisionProvider)


def test_deepseek_vision_overrides_stale_ollama_provider_and_url() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "LLM_PROVIDER": "deepseek",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_API_KEY": "secret",
            "VISION_PROVIDER": "ollama",
            "VISION_BASE_URL": "http://127.0.0.1:11434",
            "VISION_MODEL": "deepseek-flash",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    providers = build_local_providers(settings)

    assert settings.vision_provider == "openai_compatible"
    assert settings.vision_base_url == "https://api.deepseek.com"
    assert isinstance(providers.vision, OpenAICompatibleVisionProvider)


def test_deepseek_provider_alias_uses_openai_compatible_adapter() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "LLM_PROVIDER": "deepseek",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_MODEL": "deepseek-flash",
            "VOICE_AUDIO": "voice/reference.wav",
        },
    )

    assert isinstance(build_local_providers(settings).llm, OpenAICompatibleChatModel)


def test_unsupported_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="Provider must be"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={
                "LLM_PROVIDER": "unknown",
                "VOICE_AUDIO": "voice/reference.wav",
            },
        )


def test_invalid_thinking_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Thinking mode must be"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={
                "LLM_THINKING_MODE": "sometimes",
                "VOICE_AUDIO": "voice/reference.wav",
            },
        )


def test_stt_language_is_limited_to_auto_vietnamese_or_english() -> None:
    with pytest.raises(ValueError, match="STT_LANGUAGE must be"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={
                "STT_LANGUAGE": "th",
                "VOICE_AUDIO": "voice/reference.wav",
            },
        )
