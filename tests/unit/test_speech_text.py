from tutor.application.text_stream import SentenceTTSSplitter
from tutor.domain.speech_text import clean_for_tts, extract_english_for_tts


def test_clean_for_tts_removes_markdown_unicode_and_urls() -> None:
    text = "**Hello** 🙂 https://example.com  world!!!"

    assert clean_for_tts(text) == "Hello world!"


def test_extract_english_skips_explanation_lines() -> None:
    text = "Hello!\nGiải thích: Đây là lời chào.\nHow are you?"

    assert extract_english_for_tts(text) == "Hello! How are you?"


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
