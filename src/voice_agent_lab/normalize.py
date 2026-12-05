"""Rewrite text the way it should be said, before speech synthesis.

"$1,234.50" and "12/03" are fine to read but ambiguous to say. Doing the
rewrite here, in code that can be tested, means every synthesis provider is
given the same words.

Handled, in English: money in dollars and rupees (rupees use lakh and crore),
numeric dates, clock times, percentages, ordinals, numbers, phone numbers
starting with "+", long digit strings, and the markdown a chat model tends to
add. Anything not recognised is left as written, for the synthesiser to try.

Known limits:

* A four-digit number on its own is read as a quantity, so "in 2026" becomes
  "two thousand twenty-six". Years are read in pairs only inside a full date.
* Digit strings shorter than seven digits are read as quantities, including
  order numbers and PIN codes.
* A phone number without "+" is not recognised: "98765 43210" is read as two
  quantities.
* Two-digit years, ranges, fractions, units and currencies other than dollars
  and rupees are left alone.
* The words produced are English, whatever the language of the sentence.

Call it on whole sentences: a piece such as "$1," cannot be read correctly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_MONTHS = (
    "January February March April May June July August September October November December"
).split()
_IRREGULAR_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
_WESTERN = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"))
_INDIAN = ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand"))
_LIMIT = 10**15
_LONG_DIGITS = 7  # at least this many digits in a row is an identifier, not a quantity


def number_to_words(number: int, indian: bool = False) -> str:
    """Name a whole number from 0 to just under a quadrillion."""
    if not 0 <= number < _LIMIT:
        raise ValueError(f"cannot name {number}")
    if number < 20:
        return _ONES[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    scales = (_INDIAN if indian else _WESTERN) + ((100, "hundred"),)
    for size, name in scales:
        if number >= size:
            count, rest = divmod(number, size)
            words = f"{number_to_words(count, indian)} {name}"
            return f"{words} {number_to_words(rest, indian)}" if rest else words
    raise AssertionError("unreachable")


def _ordinal_words(number: int) -> str:
    words = number_to_words(number)
    cut = max(words.rfind(" "), words.rfind("-")) + 1
    head, last = words[:cut], words[cut:]
    if last in _IRREGULAR_ORDINALS:
        return head + _IRREGULAR_ORDINALS[last]
    return head + (last[:-1] + "ieth" if last.endswith("y") else last + "th")


def _year_words(year: int) -> str:
    century, rest = divmod(year, 100)
    if 2000 <= year < 2010 or century % 10 == 0 and rest < 10:
        return number_to_words(year)
    if rest == 0:
        return f"{number_to_words(century)} hundred"
    middle = "oh " if rest < 10 else ""
    return f"{number_to_words(century)} {middle}{number_to_words(rest)}"


def _digits(text: str) -> str:
    return " ".join(_ONES[int(d)] for d in text if d.isdigit())


def _quantity(text: str, indian: bool = False) -> str | None:
    """Words for "1,234" or "3.05"; ``None`` if it is too large to name."""
    whole, _, fraction = text.replace(",", "").partition(".")
    if int(whole) >= _LIMIT:
        return None
    words = number_to_words(int(whole), indian)
    return f"{words} point {_digits(fraction)}" if fraction else words


@dataclass(frozen=True)
class NormalizerConfig:
    # How "12/03" is read: day first (12 March) or month first (December 3).
    date_order: Literal["DMY", "MDY"] = "DMY"

    def __post_init__(self) -> None:
        if self.date_order not in ("DMY", "MDY"):
            raise ValueError("date_order must be 'DMY' or 'MDY'")


# digits, optionally grouped with commas (1,234 or 1,50,000)
_INT = r"(?:[0-9]{1,3}(?:,[0-9]{2,3})*,[0-9]{3}|[0-9]+)"
# not glued to a word or to another number by . / : or -
_START = r"(?<![\w.,/:\-])"
_END = r"(?![\w/:\-]|[.,][0-9])"

_MARKUP = (
    (re.compile(r"^[ \t]*(?:#{1,6}|[-*•])[ \t]+", re.MULTILINE), ""),
    (re.compile(r"`+"), ""),
    (re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*"), r"\1"),
    (re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])"), r"\1"),
)
# "+", a country code, then groups of digits, the area code possibly in brackets
_PHONE = re.compile(
    r"(?<!\w)\+("
    r"[0-9]{1,3}(?:[ \-](?:\([0-9]{2,5}\)|[0-9]{2,12})){1,4}"
    r"|[0-9]{7,15}"
    r")(?!\w)"
)
_MONEY = re.compile(
    rf"(?<!\w)(?P<minus>-)?(?P<symbol>\$|₹|Rs\.?)[ ]?(?P<amount>{_INT}(?:\.[0-9]+)?)"
    r"(?:[ ](?P<scale>thousand|million|billion|trillion|lakh|crore)\b)?"
    r"(?:/-)?(?!\w|[.,][0-9]|[\-/:][0-9])"
)
_ISO_DATE = re.compile(rf"{_START}([0-9]{{4}})-([0-9]{{2}})-([0-9]{{2}}){_END}")
_FULL_DATE = re.compile(rf"{_START}([0-9]{{1,2}})/([0-9]{{1,2}})/([0-9]{{4}}){_END}")
# without a year both parts need two digits, so "1/2" and "24/7" are not dates
_SHORT_DATE = re.compile(rf"{_START}([0-9]{{2}})/([0-9]{{2}}){_END}")
_MERIDIEM = r"(?:[ ]?(?P<meridiem>[AaPp](?:[Mm]\b|\.[Mm]\.)))"
_TIME = re.compile(
    rf"{_START}(?P<hour>[01]?[0-9]|2[0-3]):(?P<minute>[0-5][0-9]){_MERIDIEM}?(?![\w:]|\.[0-9]|-[0-9])"
)
_HOUR_ONLY = re.compile(rf"{_START}(?P<hour>1[0-2]|[1-9]){_MERIDIEM}(?!\w)")
_PERCENT = re.compile(rf"{_START}(-)?({_INT}(?:\.[0-9]+)?)[ ]?%")
_ORDINAL = re.compile(rf"{_START}([0-9]{{1,12}})(?:st|nd|rd|th)(?!\w)")
# a number still next to a currency sign or "+" belongs to something not understood
_NUMBER = re.compile(rf"{_START}(?<![$₹+])(-)?({_INT}(?:\.[0-9]+)?){_END}")


def _money(match: re.Match[str]) -> str:
    dollars = match["symbol"] == "$"
    amount, scale = match["amount"].replace(",", ""), match["scale"]
    whole, _, fraction = amount.partition(".")
    if int(whole) >= _LIMIT:
        return match[0]
    sign = "minus " if match["minus"] else ""
    major, majors = ("dollar", "dollars") if dollars else ("rupee", "rupees")
    minor, minors = ("cent", "cents") if dollars else ("paisa", "paise")
    if scale or len(fraction) > 2:  # "2.5 billion dollars", not dollars and cents
        words = _quantity(amount, indian=not dollars)
        return f"{sign}{words}{' ' + scale if scale else ''} {majors}"
    units = int(whole)
    hundredths = int(fraction.ljust(2, "0")) if fraction else 0
    parts = []
    if units or not hundredths:
        parts.append(f"{number_to_words(units, not dollars)} {major if units == 1 else majors}")
    if hundredths:
        parts.append(f"{number_to_words(hundredths)} {minor if hundredths == 1 else minors}")
    return sign + " and ".join(parts)


def _date(match: re.Match[str], day: str, month: str, year: str | None) -> str:
    try:
        # 2000 is a leap year, so 29/02 is accepted when no year is given
        date(int(year) if year else 2000, int(month), int(day))
    except ValueError:
        return match[0]
    words = f"{_MONTHS[int(month) - 1]} {_ordinal_words(int(day))}"
    return f"{words}, {_year_words(int(year))}" if year else words


def _time(match: re.Match[str]) -> str:
    hour = int(match["hour"])
    minute = int(match.groupdict().get("minute") or 0)
    meridiem = (match["meridiem"] or "").replace(".", "").upper()
    if not meridiem and (hour == 0 or hour > 12):  # 24-hour clock
        meridiem = "AM" if hour == 0 else "PM"
    hour = hour % 12 or 12
    words = number_to_words(hour)
    if minute:
        words += f" {'oh ' if minute < 10 else ''}{number_to_words(minute)}"
    elif not meridiem:
        words += " o'clock"
    if not meridiem:
        return words
    # "A.M." at the end of a sentence also carried the full stop
    rest = match.string[match.end() :]
    dotted = (match["meridiem"] or "").endswith(".") and (not rest or rest[:2].lstrip().isupper())
    return f"{words} {meridiem}{'.' if dotted else ''}"


def _signed(minus: str | None, words: str) -> str:
    return f"minus {words}" if minus else words


def _percent(match: re.Match[str]) -> str:
    words = _quantity(match[2])
    return match[0] if words is None else f"{_signed(match[1], words)} percent"


def _number(match: re.Match[str]) -> str:
    text = match[2]
    plain = text.isdigit()
    if plain and (len(text) >= _LONG_DIGITS or len(text) > 1 and text.startswith("0")):
        return _signed(match[1], _digits(text))
    words = _quantity(text)
    return match[0] if words is None else _signed(match[1], words)


def _phone(match: re.Match[str]) -> str:
    if sum(c.isdigit() for c in match[1]) < _LONG_DIGITS:
        return match[0]
    # a comma between groups gives the synthesiser a place to pause
    return "plus " + ", ".join(_digits(group) for group in re.findall(r"[0-9]+", match[1]))


def normalize_for_speech(text: str, config: NormalizerConfig | None = None) -> str:
    """Return ``text`` with symbols and numbers written out as they are said."""
    day_first = (config or NormalizerConfig()).date_order == "DMY"

    def day_month(match: re.Match[str]) -> str:
        first, second = match[1], match[2]
        day, month = (first, second) if day_first else (second, first)
        return _date(match, day, month, match[3] if match.re is _FULL_DATE else None)

    for pattern, replacement in _MARKUP:
        text = pattern.sub(replacement, text)
    # Order matters: the specific shapes go before the bare number rule.
    for pattern, rewrite in (
        (_PHONE, _phone),
        (_MONEY, _money),
        (_ISO_DATE, lambda m: _date(m, m[3], m[2], m[1])),
        (_FULL_DATE, day_month),
        (_SHORT_DATE, day_month),
        (_TIME, _time),
        (_HOUR_ONLY, _time),
        (_PERCENT, _percent),
        (_ORDINAL, lambda m: _ordinal_words(int(m[1]))),
        (_NUMBER, _number),
    ):
        text = pattern.sub(rewrite, text)
    return text
