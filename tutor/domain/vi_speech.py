"""Rewrite numbers, codes, and units in Vietnamese text as spoken words.

The Vietnamese Piper voice reads digits poorly: "10.000" becomes "mười ngàn
không trăm", "191" becomes a number instead of a short code, "*098#" loses its
symbols, and "đ" is read as "d". Replies from the scenario agents are full of
prices, phone numbers, SMS syntax, and dates, so each sentence is converted to
words before TTS. The text on screen is unchanged.

Pure functions only: no provider SDKs, no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Callable

DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_SCALES = ("", "nghìn", "triệu", "tỷ")

# Letter names a Vietnamese listener expects when a code is spelled out.
_LETTERS = {
    "A": "a",
    "B": "bê",
    "C": "xê",
    "D": "đê",
    "Đ": "đê",
    "E": "e",
    "F": "ép",
    "G": "gờ",
    "H": "hát",
    "I": "i",
    "J": "gi",
    "K": "ca",
    "L": "lờ",
    "M": "mờ",
    "N": "nờ",
    "O": "o",
    "P": "pê",
    "Q": "quy",
    "R": "rờ",
    "S": "ét",
    "T": "tê",
    "U": "u",
    "V": "vê",
    "W": "vê kép",
    "X": "ích",
    "Y": "i",
    "Z": "dét",
}
# Words written in capitals that are read as words, not spelled.
_CAPITAL_WORDS = {
    "HUY": "huỷ",
    "SMS": "ét em ét",
    "SJC": "ét gi xê",
    "TV": "ti vi",
    "OTT": "ô tê tê",
    "VIP": "víp",
    "ATM": "a tê em",
    "QR": "kiu a",
    "USD": "đô la",
    "VND": "đồng",
    "VNĐ": "đồng",
    "GB": "gi ga bai",
    "MB": "mê ga bai",
    "OK": "ô kê",
    "ID": "ai đi",
    "Y": "y",
    "PIN": "pin",
}
_UNITS = {
    "gb": "gi ga bai",
    "mb": "mê ga bai",
    "kb": "ki lô bai",
    "km": "ki lô mét",
    "kg": "ki lô gam",
    "mm": "mi li mét",
    "cm": "xen ti mét",
    "m": "mét",
    "oz": "ao xơ",
    "%": "phần trăm",
    "°c": "độ xê",
    "usd": "đô la",
    "h": "giờ",
    "p": "phút",
}
_PER_UNITS = {
    "ngày": "một ngày",
    "tháng": "một tháng",
    "năm": "một năm",
    "lượng": "một lượng",
    "oz": "một ao xơ",
    "giờ": "một giờ",
    "lần": "một lần",
    "người": "một người",
    "kg": "một ki lô gam",
    "chỉ": "một chỉ",
}


def number_words(value: int) -> str:
    """Read a non-negative integer the way Vietnamese speakers say it."""
    if value < 0:
        return "âm " + number_words(-value)
    if value == 0:
        return DIGITS[0]
    if value >= 10**12:
        return digit_words(str(value))
    groups: list[int] = []
    while value:
        groups.append(value % 1000)
        value //= 1000
    words: list[str] = []
    top = len(groups) - 1
    for index in range(top, -1, -1):
        group = groups[index]
        if group == 0:
            continue
        words.append(_hundreds(group, full=index != top))
        if _SCALES[index]:
            words.append(_SCALES[index])
    return " ".join(words)


def _hundreds(value: int, *, full: bool) -> str:
    hundreds, rest = divmod(value, 100)
    tens, ones = divmod(rest, 10)
    words: list[str] = []
    if hundreds or full:
        words += [DIGITS[hundreds], "trăm"]
    if tens == 0:
        if ones:
            if words:
                words.append("linh")
            words.append(DIGITS[ones])
        return " ".join(words)
    if tens == 1:
        words.append("mười")
    else:
        words += [DIGITS[tens], "mươi"]
    if ones == 1:
        words.append("mốt" if tens > 1 else "một")
    elif ones == 4:
        words.append("tư" if tens > 1 else "bốn")
    elif ones == 5:
        words.append("lăm")
    elif ones:
        words.append(DIGITS[ones])
    return " ".join(words)


def digit_words(digits: str, *, group: int = 0) -> str:
    """Read digits one by one; ``group`` inserts a pause every n digits."""
    spoken = [DIGITS[int(d)] for d in digits if d.isdigit()]
    if group and len(spoken) > group:
        parts = [" ".join(spoken[i : i + group]) for i in range(0, len(spoken), group)]
        return ", ".join(parts)
    return " ".join(spoken)


def _phone_words(digits: str) -> str:
    # 0981 234 567 -> "không chín tám một, hai ba bốn, năm sáu bảy"
    if len(digits) == 10:
        chunks = (digits[:4], digits[4:7], digits[7:])
    else:
        chunks = tuple(digits[i : i + 3] for i in range(0, len(digits), 3))
    return ", ".join(digit_words(chunk) for chunk in chunks)


def _decimal_words(whole: str, fraction: str) -> str:
    fraction = fraction.rstrip("0")
    if not fraction:
        return number_words(int(whole))
    if len(fraction) <= 2 and not fraction.startswith("0"):
        tail = number_words(int(fraction))
    else:
        tail = digit_words(fraction)
    return f"{number_words(int(whole))} phẩy {tail}"


def _spell_code(code: str) -> str:
    """ST10K -> "ét tê mười ca", 5G150 -> "năm gờ một trăm năm mươi"."""
    upper = code.upper()
    if upper in _CAPITAL_WORDS:
        return _CAPITAL_WORDS[upper]
    words: list[str] = []
    for part in re.findall(r"\d+|[^\W\d_]", code):
        if part.isdigit():
            words.append(
                number_words(int(part)) if len(part) <= 4 else digit_words(part)
            )
        else:
            words.append(_LETTERS.get(part.upper(), part.lower()))
    return " ".join(words)


Rule = tuple[re.Pattern[str], Callable[[re.Match[str]], str]]


def _int(text: str) -> int:
    return int(text.replace(".", "").replace(" ", ""))


def _money(match: re.Match[str]) -> str:
    amount = _int(match["amount"])
    multiplier = {"k": 1_000, "nghìn": 1_000, "ngàn": 1_000, "tr": 1_000_000}.get(
        (match["mult"] or "").lower(), 1
    )
    words = number_words(amount * multiplier)
    per = match["per"]
    return f"{words} đồng" + (
        f" {_PER_UNITS.get(per.lower(), 'một ' + per)}" if per else ""
    )


def _date(match: re.Match[str]) -> str:
    day, month, year = int(match["d"]), int(match["m"]), match["y"]
    prefix = "" if match["lead"] else "ngày "
    text = f"{prefix}{number_words(day)} tháng {number_words(month)}"
    if year:
        text += f" năm {number_words(int(year))}"
    return (match["lead"] or "") + text


def _iso_date(match: re.Match[str]) -> str:
    year, month, day = (int(part) for part in match.group(1, 2, 3))
    return (
        f"ngày {number_words(day)} tháng {number_words(month)} năm {number_words(year)}"
    )


def _time(match: re.Match[str]) -> str:
    hours, minutes = int(match["h"]), int(match["mi"])
    text = f"{number_words(hours)} giờ"
    if minutes:
        text += f" {number_words(minutes)} phút"
    return text


def _ussd(match: re.Match[str]) -> str:
    spoken = []
    for char in match.group(0):
        if char == "*":
            spoken.append("sao")
        elif char == "#":
            spoken.append("thăng")
        else:
            spoken.append(DIGITS[int(char)])
    return " ".join(spoken)


def _keyword_digits(match: re.Match[str]) -> str:
    return f"{match['kw']} {digit_words(match['num'])}"


def _phone(match: re.Match[str]) -> str:
    return _phone_words(re.sub(r"\D", "", match.group(0)))


def _measure(match: re.Match[str]) -> str:
    number = match["num"]
    unit = match["unit"]
    if "," in number or re.fullmatch(r"\d+\.\d{1,2}", number):
        whole, _, fraction = number.replace(",", ".").partition(".")
        words = _decimal_words(whole, fraction)
    else:
        words = number_words(_int(number))
    return f"{words} {_UNITS.get(unit.lower(), unit)}"


def _ratio(match: re.Match[str]) -> str:
    return f"{match['a']} trên {match['b']}"


def _per(match: re.Match[str]) -> str:
    unit = match["unit"]
    return f"{match['before']} {_PER_UNITS.get(unit.lower(), 'một ' + unit)}"


def _decimal(match: re.Match[str]) -> str:
    return _decimal_words(match["whole"], match["fraction"])


def _thousands(match: re.Match[str]) -> str:
    return number_words(_int(match.group(0)))


def _integer(match: re.Match[str]) -> str:
    digits = match.group(0)
    if len(digits) > 1 and digits.startswith("0"):
        return digit_words(digits)
    if len(digits) > 12:
        return digit_words(digits)
    return number_words(int(digits))


_NUM = r"\d{1,3}(?:\.\d{3})+|\d+"
_RULES: tuple[Rule, ...] = (
    # *098#, *101#: USSD codes, read symbol by symbol.
    (re.compile(r"\*[\d*]+#"), _ussd),
    # 2026-12-06
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), _iso_date),
    # 05/12/2026, ngày 5/12
    (
        re.compile(
            r"(?P<lead>\b[Nn]gày\s)?\b(?P<d>0?[1-9]|[12]\d|3[01])/(?P<m>0?[1-9]|1[0-2])"
            r"(?:/(?P<y>\d{4}))?\b(?!\s*(?:GB|MB|gb|mb))"
        ),
        _date,
    ),
    # 14:20, 0:00
    (re.compile(r"\b(?P<h>[01]?\d|2[0-3]):(?P<mi>[0-5]\d)\b"), _time),
    # Phone numbers: 10-11 digits starting with 0 or +84, digit by digit.
    (
        re.compile(
            r"(?<!\d)(?<!\d\.)(?:\+84|0)\d{2,3}[ .]?\d{3}[ .]?\d{3,4}(?!\d)(?!\.\d)"
        ),
        _phone,
    ),
    # Hotlines (1800 8098) and long digit strings are read digit by digit.
    (
        re.compile(r"\b1[89]00[ .]?\d{4,6}\b|\b\d{8,}\b"),
        lambda m: digit_words(m.group(0)),
    ),
    # "gửi 191", "tổng đài 198", "đuôi 567": short codes are read digit by digit.
    (
        re.compile(
            r"(?P<kw>\b(?:gửi|tổng đài|đầu số|số đuôi|đuôi|mã số|mã|số cuối)"
            r"(?: là)?)\s+(?P<num>\d{2,6})\b",
            re.IGNORECASE,
        ),
        _keyword_digits,
    ),
    # Money: 10.000 đồng, 4.950.000 đ, 50k, 50 nghìn đồng, 128.400.000 đ/lượng
    (
        re.compile(
            rf"(?P<amount>{_NUM})\s?(?P<mult>k|nghìn|ngàn|tr)?\s?"
            r"(?:đồng|đ|VNĐ|VND|vnđ)(?![\w])(?:\s?/\s?(?P<per>[^\W\d_]+))?"
        ),
        _money,
    ),
    (
        re.compile(
            rf"(?P<amount>{_NUM})\s?(?P<mult>k|tr)\b(?:\s?/\s?(?P<per>[^\W\d_]+))?"
        ),
        _money,
    ),
    # Number with unit: 2GB, 1.0GB, 24h, 30%, 3.932 USD, 25°C
    (
        re.compile(
            r"(?P<num>\d{1,3}(?:\.\d{3})+|\d+(?:[.,]\d{1,2})?)\s?"
            r"(?P<unit>GB|MB|KB|gb|mb|km|kg|mm|cm|oz|USD|%|°C|h|p)(?![\w])"
        ),
        _measure,
    ),
    # Codes mixing letters and digits: ST10K, SD70, 5G150, 4G, 5G230B.
    (
        re.compile(r"\b(?=[A-Za-z]*\d)(?=\d*[A-Z])[A-Z0-9]*[A-Z][A-Z0-9]*\b|\b\d+G\b"),
        lambda m: _spell_code(m.group(0)),
    ),
    # Spelled-out syntax: S-T-10-K
    (
        re.compile(r"\b[A-Z0-9]{1,3}(?:-[A-Z0-9]{1,3}){2,}\b"),
        lambda m: ", ".join(_spell_code(p) for p in m.group(0).split("-")),
    ),
    # Ratio between already-spoken quantities: "1.0/1.0" leftovers.
    (re.compile(r"(?P<a>\d[\d.,]*)\s?/\s?(?P<b>\d[\d.,]*)"), _ratio),
    # Per-unit after words: "gi ga/ngày" -> "gi ga một ngày"
    (
        re.compile(
            r"(?P<before>[^\W\d_]+)\s?/\s?(?P<unit>ngày|tháng|năm|lượng|oz|giờ|lần|người|kg|chỉ)\b"
        ),
        _per,
    ),
    (re.compile(r"\b(?P<whole>\d+)[.,](?P<fraction>\d{1,2})\b(?![.,]\d)"), _decimal),
    (re.compile(r"(?<=\w)\s?/\s?(?=\w)"), lambda _m: " trên "),
    (re.compile(r"\b\d{1,3}(?:\.\d{3})+\b"), _thousands),
    (re.compile(r"\d+"), _integer),
    # Remaining capital acronyms: SJC, SMS, HUY.
    (re.compile(r"\b[A-ZĐ]{2,5}\b"), lambda m: _spell_code(m.group(0))),
)


def normalize_vietnamese_speech(text: str) -> str:
    """Return ``text`` with numbers, codes, and units written as words."""
    for pattern, replace in _RULES:
        text = pattern.sub(replace, text)
    # English loanwords the Vietnamese voice misreads.
    text = re.sub(r"\bdata\b", "đa ta", text, flags=re.IGNORECASE)
    text = text.replace("&", " và ").replace("+", " cộng ")
    return re.sub(r"[ \t]+", " ", text).strip()


_DIGIT_WORDS = {word: str(index) for index, word in enumerate(DIGITS)}
_DIGIT_WORDS.update({"linh": "0", "lẻ": "0", "bẩy": "7"})
_DIGIT_RUN = re.compile(
    r"\b(?:" + "|".join(sorted(_DIGIT_WORDS, key=len, reverse=True)) + r")"
    r"(?:[ ,.\-]+(?:"
    + "|".join(sorted(_DIGIT_WORDS, key=len, reverse=True))
    + r"))+\b",
    re.IGNORECASE,
)
MIN_SPOKEN_DIGITS = 4


def spoken_digits_to_numbers(text: str) -> str:
    """Turn digit-by-digit speech into digits: "bốn năm sáu bảy" -> "4567".

    Speech recognition writes phone numbers and ID digits as words, and a
    language model miscounts long runs of them. Only runs of at least four
    digit words are converted, so "ba bốn năm nay" stays as it is.
    """

    def convert(match: re.Match[str]) -> str:
        words = re.findall(r"[^\W\d_]+", match.group(0).lower())
        if len(words) < MIN_SPOKEN_DIGITS:
            return match.group(0)
        return "".join(_DIGIT_WORDS[word] for word in words)

    return _DIGIT_RUN.sub(convert, text)
