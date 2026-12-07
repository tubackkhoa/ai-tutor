from pathlib import Path

import pytest

from tutor.adapters.llm.ollama import OllamaChatModel
from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.vision.ollama import OllamaVisionProvider
from tutor.config import Settings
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
    assert isinstance(providers.llm, OllamaChatModel)
    assert isinstance(providers.vision, OllamaVisionProvider)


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
