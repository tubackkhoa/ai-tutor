from pathlib import Path

import pytest

from tutor.adapters.openai_compatible import (
    OpenAICompatibleChatModel,
    OpenAICompatibleVisionProvider,
)
from tutor.adapters.stt.routed import LanguageRoutedSTT
from tutor.adapters.tts.chotu_onnx import ChotuOnnxTTS
from tutor.adapters.tts.pipecat_piper import PipecatPiperTTS
from tutor.adapters.tts.routed import LanguageRoutedTTS
from tutor.config import Settings
from tutor.runtime.providers import build_local_providers


def test_edge_runtime_defaults_to_pipecat_whisper_and_chotu() -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"SPOKEN_LANGUAGES": "en,vi"},
    )

    providers = build_local_providers(settings)

    assert settings.lid_model == (
        Path(__file__).parents[2] / "models/faster-whisper/tiny"
    )
    assert settings.stt_model_en == (
        Path(__file__).parents[2] / "models/faster-whisper/base.en"
    )
    assert settings.stt_model_vi == (
        Path(__file__).parents[2] / "models/sherpa-onnx/gipformer1.5-68M-rnnt-int8"
    )
    assert settings.stt_engine_en == "pipecat_whisper"
    assert settings.stt_engine_vi == "sherpa_zipformer"
    assert settings.stt_compute_type == "int8"
    assert settings.lid_min_confidence == 0.55
    assert settings.default_language == "en"
    assert settings.tts_voice_en.name == "en_US-lessac-high.onnx"
    assert settings.tts_voice_vi.name == "vi_VN-vais1000-medium.onnx"
    assert settings.tts_engine == "chotu"
    assert settings.tts_chotu_languages == ("en", "vi")
    assert settings.tts_chotu_english == "en-us"
    assert isinstance(providers.stt, LanguageRoutedSTT)


def _chotu_files(root: Path) -> None:
    (root / "models/chotu").mkdir(parents=True)
    for name in ("chotu_vi_int8.onnx", "vocab.json", "vn_clone.bin"):
        (root / "models/chotu" / name).write_bytes(b"x")


def test_chotu_speaks_every_language_when_its_files_exist(tmp_path: Path) -> None:
    _chotu_files(tmp_path)
    settings = Settings.from_env(root=tmp_path, env={})

    tts = build_local_providers(settings).tts

    assert isinstance(tts, ChotuOnnxTTS)
    assert tts.sample_rate == 24_000


def test_voice_styles_can_be_turned_off(tmp_path: Path) -> None:
    _chotu_files(tmp_path)
    for env, speaks_styles in (({}, True), ({"TTS_STYLES": "false"}, False)):
        settings = Settings.from_env(root=tmp_path, env=env)
        tts = build_local_providers(settings).tts
        assert isinstance(tts, ChotuOnnxTTS)
        assert tts.speaks_styles is speaks_styles


def test_chotu_shares_replies_with_piper_for_its_unlisted_languages(
    tmp_path: Path,
) -> None:
    _chotu_files(tmp_path)
    settings = Settings.from_env(
        root=tmp_path, env={"SPOKEN_LANGUAGES": "en,vi", "TTS_CHOTU_LANGUAGES": "vi"}
    )

    tts = build_local_providers(settings).tts

    assert isinstance(tts, LanguageRoutedTTS)


def test_missing_chotu_files_keep_piper(tmp_path: Path) -> None:
    settings = Settings.from_env(root=tmp_path, env={"TTS_ENGINE": "chotu"})

    assert isinstance(build_local_providers(settings).tts, PipecatPiperTTS)


def test_chotu_english_phonemes_are_validated() -> None:
    with pytest.raises(ValueError, match="TTS_CHOTU_ENGLISH"):
        Settings.from_env(root=Path("/tmp"), env={"TTS_CHOTU_ENGLISH": "fr"})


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


def test_lid_confidence_is_validated() -> None:
    with pytest.raises(ValueError, match="LID_MIN_CONFIDENCE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"LID_MIN_CONFIDENCE": "1.5"},
        )


def test_stt_compute_type_is_validated() -> None:
    with pytest.raises(ValueError, match="STT_COMPUTE_TYPE"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"STT_COMPUTE_TYPE": "float16"},
        )


def test_stt_engine_is_validated() -> None:
    with pytest.raises(ValueError, match="STT engines"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"STT_ENGINE_VI": "unknown"},
        )


def test_companion_default_language_supports_bilingual_mode() -> None:
    for configured, expected in (("auto", "en"), ("en", "en"), ("vi", "vi")):
        settings = Settings.from_env(
            root=Path(__file__).parents[2],
            env={"COMPANION_LANGUAGE": configured, "SPOKEN_LANGUAGES": "en,vi"},
        )
        assert settings.default_language == expected


@pytest.mark.parametrize(
    ("value", "expected"), [("", None), ("0", None), (" 600 ", 600)]
)
def test_reply_token_cap_is_optional(value: str, expected: int | None) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"LLM_MAX_TOKENS": value},
    )

    assert settings.llm_max_tokens == expected


def test_negative_reply_token_cap_is_rejected() -> None:
    with pytest.raises(ValueError, match="LLM_MAX_TOKENS"):
        Settings.from_env(
            root=Path(__file__).parents[2],
            env={"LLM_MAX_TOKENS": "-1"},
        )


def test_single_spoken_language_skips_language_id_and_english_models() -> None:
    root = Path(__file__).parents[2]
    settings = Settings.from_env(
        root=root,
        env={
            "SPOKEN_LANGUAGES": "vi",
            "STT_ENGINE_VI": "sherpa_zipformer",
            "TTS_ENGINE": "piper",
        },
    )

    providers = build_local_providers(settings)

    assert settings.spoken_languages == ("vi",)
    assert settings.default_language == "vi"
    assert not isinstance(providers.stt, LanguageRoutedSTT)
    assert isinstance(providers.tts, PipecatPiperTTS)
    assert providers.tts.name == "Pipecat Piper (Vietnamese)"


def test_spoken_languages_default_to_vietnamese_and_are_validated() -> None:
    root = Path(__file__).parents[2]

    defaults = Settings.from_env(root=root, env={})
    assert defaults.spoken_languages == ("vi",)
    assert defaults.default_language == "vi"
    # No language ID before every voice turn: Vietnamese speech recognition only.
    assert not isinstance(build_local_providers(defaults).stt, LanguageRoutedSTT)
    with pytest.raises(ValueError, match="COMPANION_TIMEZONE"):
        Settings.from_env(root=root, env={"COMPANION_TIMEZONE": "Mars/Base"})
    with pytest.raises(ValueError, match="SPOKEN_LANGUAGES"):
        Settings.from_env(root=root, env={"SPOKEN_LANGUAGES": "fr"})


def test_piper_speakers_are_read_from_settings() -> None:
    root = Path(__file__).parents[2]
    settings = Settings.from_env(
        root=root,
        env={
            "SPOKEN_LANGUAGES": "en,vi",
            "TTS_ENGINE": "piper",
            "TTS_SPEAKER_EN": " p270 ",
            "TTS_SPEAKER_VI": "",
        },
    )

    providers = build_local_providers(settings)

    assert settings.tts_speaker_en == "p270"
    assert isinstance(providers.tts, PipecatPiperTTS)
    assert providers.tts._speakers == {"en": "p270"}
