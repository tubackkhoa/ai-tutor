"""Text to phoneme ids for Chotu-TTS Vietnamese voices.

Adapted from the Chotu-TTS Vietnamese fork (``chotu_tts.cli.vi_g2p`` and
``chotu_tts.cli.textnorm``, Apache-2.0). It must phonemize exactly as the voice
was trained, so keep it in step with the fork that exported the model.

Vietnamese syllables carry one tone token (``1``-``6``) placed before the
vowel; English words inside a Vietnamese sentence are phonemized as US English.
``uccharan`` (a small Rust wheel) is imported only when text is phonemized.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Literal

Region = Literal["north", "south"]
EnglishAccent = Literal["en-us", "en-gb"]

BOS_EOS_ID = 0

_CONTOURS: dict[str, dict[str, str]] = {
    "north": {"˧": "1", "˨˩": "2", "˧˩˨": "3", "˧ˀ˥": "4", "˨˦": "5", "˨˩ʔ": "6"},
    "south": {"˧": "1", "˨˩": "2", "˨˩˦": "3", "˧˥": "5", "˨˩˨": "6"},
}
_LANG = {"north": "vi", "south": "vi-vn-x-south"}
_TONED = re.compile(r"[ˈˌ]([^\sˈˌ˥˦˧˨˩]*)([˥˦˧˨˩][˥˦˧˨˩ˀ]*ʔ?)")
_VI_SYLLABLE = re.compile(
    r"^(ngh|ng|nh|gh|gi|kh|ph|qu|th|tr|ch|[bcdghklmnprstvx])?"
    r"(uye|oai|oay|uay|uya|ieu|yeu|uoi|uou|oeo|oao|"
    r"ie|ye|uo|ua|ia|oa|oe|ue|uy|ai|ao|au|ay|eo|eu|iu|oi|ui|uu|[aeiouy])"
    r"(ng|nh|ch|[cmnpt])?$"
)
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def region_of(voice: str) -> Region:
    """Voice names are ``vn_*`` (Northern) or ``vs_*`` (Southern)."""
    return "south" if voice.startswith("vs_") else "north"


def is_english_word(word: str) -> bool:
    """ASCII word that cannot be spelled as a Vietnamese syllable."""
    return word.isascii() and not _VI_SYLLABLE.match(word.lower())


def phonemize_vietnamese(text: str, region: Region = "north") -> str:
    """Vietnamese with English code-switching, as the voice was trained."""
    import uccharan

    text = unicodedata.normalize("NFC", " ".join(text.split()))
    text = uccharan.normalize(text, "vi").text

    runs: list[tuple[bool, str]] = []
    english, start = False, 0
    for match in _WORD.finditer(text):
        is_english = is_english_word(match.group())
        if is_english != english:
            if text[start : match.start()].strip():
                runs.append((english, text[start : match.start()]))
                start = match.start()
            english = is_english
    if text[start:].strip():
        runs.append((english, text[start:]))

    parts: list[str] = []
    for is_english, chunk in runs:
        if is_english:
            parts.append(uccharan.phonemize(chunk.strip(), "en-us", profile="kokoro"))
            continue
        ipa = uccharan.phonemize(chunk.strip(), _LANG[region], improved=True)
        ipa = _TONED.sub(_tone_replacer(region), ipa)
        parts.append(_keep_southern_v(chunk, ipa) if region == "south" else ipa)
    joined = " ".join(part.strip() for part in parts if part.strip())
    return re.sub(r"\s+([,.!?;:…])", r"\1", joined)


def phonemize_english(text: str, accent: EnglishAccent = "en-us") -> str:
    import uccharan

    return uccharan.phonemize(" ".join(text.split()), accent, profile="kokoro")


def to_ids(phonemes: str, vocab: Mapping[str, int]) -> list[int]:
    """BOS + known phoneme ids + EOS; unknown symbols are dropped."""
    ids = [BOS_EOS_ID]
    ids.extend(int(vocab[symbol]) for symbol in phonemes if symbol in vocab)
    ids.append(BOS_EOS_ID)
    return ids


def _tone_replacer(region: Region):
    table = _CONTOURS[region]

    def replace(match: re.Match[str]) -> str:
        return table[match.group(2)] + match.group(1)

    return replace


def _keep_southern_v(text: str, ipa: str) -> str:
    """Keep /v/ apart from /j/ (vi vs. di), as current Southern speech does."""
    words, phones = text.split(), ipa.split()
    if len(words) != len(phones):
        return ipa
    return " ".join(
        (
            re.sub("j", "v", phone, count=1)
            if re.match(r"\W*v", word, re.IGNORECASE)
            else phone
        )
        for word, phone in zip(words, phones, strict=True)
    )
