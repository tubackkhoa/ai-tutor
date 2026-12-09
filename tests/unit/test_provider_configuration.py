from pathlib import Path

import pytest

from tutor.adapters.llm.ollama import OllamaChatModel
from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.faster_whisper import FasterWhisperSTT
from tutor.adapters.stt.openvino_whisper import OpenVINOWhisperSTT
from tutor.adapters.stt.sherpa_onnx_moonshine import SherpaOnnxMoonshineSTT
from tutor.adapters.tts.chatterbox_clone import ChatterboxClonedTTS
from tutor.adapters.tts.piper import PiperTTS
from tutor.adapters.tts.sherpa_pocket import SherpaPocketTTS
from tutor.adapters.vision.ollama import OllamaVisionProvider
from tutor.config import Settings
from tutor.runtime.providers import build_local_providers


def test_edge_runtime_defaults_to_sherpa_moonshine_with_piper_selected() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"TTS_ENGINE": "piper"},
    )

    providers = build_local_providers(settings)

    assert settings.stt_engine == "sherpa_onnx"
    assert settings.stt_model == "models/sherpa-onnx/moonshine-tiny-en-int8"
    assert settings.stt_compute_type == "int8"
    assert settings.companion_language == "en"
    assert settings.stt_language == "en"
    assert settings.tts_engine == "piper"
    assert isinstance(providers.stt, SherpaOnnxMoonshineSTT)
    assert isinstance(providers.tts, PiperTTS)


def test_openvino_stt_remains_selectable() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_ENGINE": "openvino",
            "STT_MODEL": "OpenVINO/whisper-base-int8-ov",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.stt, OpenVINOWhisperSTT)


def test_faster_whisper_stt_remains_selectable() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_ENGINE": "faster_whisper",
            "STT_MODEL": "models/faster-whisper/base",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.stt, FasterWhisperSTT)


def test_chatterbox_cloned_tts_remains_selectable(tmp_path: Path) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"voice")
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_ENGINE": "chatterbox_nano",
            "VOICE_AUDIO": str(reference),
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.tts, ChatterboxClonedTTS)


def test_sherpa_pocket_cloned_tts_is_explicit_only(tmp_path: Path) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"voice")
    model_dir = tmp_path / "pocket"
    model_dir.mkdir()
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_ENGINE": "sherpa_pocket",
            "VOICE_AUDIO": str(reference),
            "TTS_SHERPA_MODEL": str(model_dir),
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.tts, SherpaPocketTTS)


def test_tts_auto_uses_safe_piper(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"voice")
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_ENGINE": "auto",
            "VOICE_AUDIO": str(reference),
            "TTS_SHERPA_MODEL": str(tmp_path / "missing-pocket"),
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.tts, PiperTTS)


def test_deepseek_openai_compatible_configuration() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "LLM_PROVIDER": "openai-compatible",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_MODEL": "deepseek-flash",
            "LLM_API_KEY": "secret",
            "VISION_PROVIDER": "ollama",
            "VISION_MODEL": "vision-model",
        },
    )

    providers = build_local_providers(settings)

    assert settings.llm_provider == "openai_compatible"
    assert settings.llm_model == "deepseek-flash"
    assert isinstance(providers.llm, OpenAICompatibleChatModel)
    assert isinstance(providers.vision, OllamaVisionProvider)


def test_ollama_can_be_selected_for_lan_inference() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "LLM_PROVIDER": "ollama",
            "LLM_BASE_URL": "http://192.168.1.10:11434",
            "LLM_MODEL": "small-model",
        },
    )

    providers = build_local_providers(settings)

    assert isinstance(providers.llm, OllamaChatModel)


def test_deepseek_vision_model_selects_openai_compatible_provider() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "LLM_PROVIDER": "deepseek",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_API_KEY": "secret",
            "VISION_MODEL": "deepseek-flash",
        },
    )

    providers = build_local_providers(settings)

    assert settings.vision_provider == "openai_compatible"
    assert isinstance(providers.vision, OpenAICompatibleVisionProvider)


def test_unsupported_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="Provider must be"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"LLM_PROVIDER": "unknown"},
        )


def test_stt_language_is_limited_to_english() -> None:
    for language in ("auto", "vi", "th"):
        with pytest.raises(ValueError, match="STT_LANGUAGE must be"):
            Settings.from_env(
                root=Path(__file__).parents[2],
                env={"STT_LANGUAGE": language},
            )


def test_stt_fallback_language_cannot_be_auto() -> None:
    with pytest.raises(ValueError, match="STT_FALLBACK_LANGUAGE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"STT_FALLBACK_LANGUAGE": "auto"},
        )


def test_stt_engine_is_validated() -> None:
    with pytest.raises(ValueError, match="STT_ENGINE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"STT_ENGINE": "unknown"},
        )


def test_companion_language_is_english_only() -> None:
    with pytest.raises(ValueError, match="COMPANION_LANGUAGE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"COMPANION_LANGUAGE": "vi"},
        )


def test_tts_engine_is_validated() -> None:
    with pytest.raises(ValueError, match="TTS_ENGINE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"TTS_ENGINE": "unknown"},
        )
