from tutor.application.text_stream import SentenceTTSSplitter
from tutor.domain.speech_text import (
    clean_for_tts,
    extract_speech_for_tts,
    normalize_transcript,
    speech_language,
)


def test_clean_for_tts_removes_markdown_unicode_and_urls() -> None:
    text = "**Hello** 🙂 https://example.com  world!!!"

    assert clean_for_tts(text) == "Hello world!"


def test_extract_speech_skips_explanation_lines() -> None:
    text = "Hello!\nGiải thích: Đây là lời chào.\nHow are you?"

    assert extract_speech_for_tts(text) == "Hello! How are you?"


def test_clean_for_tts_preserves_vietnamese_speech() -> None:
    assert clean_for_tts("Xin chào! Tôi thích trà xanh.") == (
        "Xin chào! Tôi thích trà xanh."
    )


def test_speech_language_routes_piper_voice() -> None:
    assert speech_language("Xin chào, hôm nay bạn khỏe không?") == "vi"
    assert speech_language("Hello, how are you today?") == "en"


def test_clean_for_tts_blocks_unsupported_scripts() -> None:
    assert clean_for_tts("你好，今天好吗？") == ""


def test_normalize_transcript_collapses_decoder_punctuation_loop() -> None:
    assert normalize_transcript("Hi," + "!" * 120 + " How are you?") == (
        "Hi! How are you?"
    )


def test_normalize_transcript_collapses_repeated_word_loop() -> None:
    assert normalize_transcript("Hello hello hello hello there") == ("Hello there")


def test_sentence_splitter_streams_complete_sentences() -> None:
    splitter = SentenceTTSSplitter()

    first = splitter.feed("Hello my friend. ")
    final = splitter.flush()

    assert first == ["Hello my friend."]
    assert final == []


def test_sentence_splitter_flushes_partial_line() -> None:
    splitter = SentenceTTSSplitter()

    assert splitter.feed("A short reply") == []
    assert splitter.flush() == ["A short reply"]


def test_sentence_splitter_releases_long_first_clause_early() -> None:
    splitter = SentenceTTSSplitter()

    ready = splitter.feed(
        "Paris has around two million people in the city itself, and if you "
        "count the suburbs, it is more like twelve million. "
    )

    assert ready == [
        "Paris has around two million people in the city itself,",
        "and if you count the suburbs, it is more like twelve million.",
    ]


def test_sentence_splitter_keeps_short_first_clause_whole() -> None:
    splitter = SentenceTTSSplitter()

    assert splitter.feed("Hi Tu, the capital is Paris. ") == [
        "Hi Tu, the capital is Paris."
    ]
