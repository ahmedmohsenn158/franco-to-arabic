"""Module 1: deterministic normalization of Franco sources and Egyptian targets.

The same `transform_franco` runs on the training data and on the hidden test
inputs, so the model always sees identically normalized text.

Franco:   lowercase -> emoji and pictograph removal -> stray characters
          -> percent sign ("%")
          -> source symbols ("," "?" ";" "." 0-9; no tatweel, no Arabic diacritics)
          -> whitespace normalization
Egyptian: emoji and pictograph removal -> stray characters
          -> extended Arabic-Indic digits -> Western digits
          -> percent sign (Arabic percent sign) -> target punctuation ("،" "؟" "؛")
          -> whitespace normalization

The Franco side writes "%", ",", "?" and ";", the Egyptian side writes the
Arabic percent sign, "،", "؟" and "؛" (e.g. 12,999 -> ١٢،٩٩٩).
Dots stay dots on both sides (decimals, dates, IP addresses, versions: 3.5 -> ٣.٥).
Stray characters (both sides): the replacement character U+FFFD and Latin
combining accents left on their own (an accent after a Latin letter is
composed with it first: e + U+0301 -> é).

Deliberately NOT changed: Franco numerals (2, 3, 5, 6, 7, 8, 9 are letters),
target diacritics and tatweel, letter variants (أ/إ/آ/ا, ى/ي, ة/ه), other
punctuation (including repeated runs) and line/paragraph structure. CER is computed on the
raw reference, so the model must reproduce all of them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import emoji

from .script_detection import PICTOGRAPH_RE

# Percent signs (ASCII and Arabic); see NormalizationConfig.
ASCII_PERCENT = "%"
ARABIC_PERCENT = chr(0x066A)
PERCENT_SIGNS = (ASCII_PERCENT, ARABIC_PERCENT)

# The Arabic decimal and
# thousands separators (U+066B, U+066C) are folded as well.
ARABIC_COMMA = chr(0x060C)
ARABIC_QUESTION_MARK = chr(0x061F)
ARABIC_SEMICOLON = chr(0x061B)
ARABIC_DECIMAL_SEPARATOR = chr(0x066B)
ARABIC_THOUSANDS_SEPARATOR = chr(0x066C)
TATWEEL = chr(0x0640)
# Arabic diacritics and Quranic marks (U+064B-U+065F, U+0670, U+06D6-U+06ED).
ARABIC_MARKS = "".join(
    chr(cp)
    for first, last in ((0x064B, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06ED))
    for cp in range(first, last + 1)
)
REPLACEMENT_CHARACTER = chr(0xFFFD)
# Every Arabic punctuation mark found in the Franco after Module 1 (full
# corpus check): the Quran brackets follow their Unicode category (U+FD3F
# opens, U+FD3E closes).
SOURCE_PUNCTUATION = {
    ARABIC_COMMA: ",",
    ARABIC_QUESTION_MARK: "?",
    ARABIC_SEMICOLON: ";",
    chr(0x06D4): ".",  # Arabic full stop
    chr(0xFD3F): "(",  # ornate parenthesis (opening)
    chr(0xFD3E): ")",  # ornate parenthesis (closing)
    ARABIC_DECIMAL_SEPARATOR: ".",
    ARABIC_THOUSANDS_SEPARATOR: ",",
}
TARGET_PUNCTUATION = {
    ",": ARABIC_COMMA,
    "?": ARABIC_QUESTION_MARK,
    ";": ARABIC_SEMICOLON,
    ARABIC_DECIMAL_SEPARATOR: ".",
    ARABIC_THOUSANDS_SEPARATOR: ARABIC_COMMA,
}


# Configuration
@dataclass(frozen=True)
class NormalizationConfig:
    lowercase_franco: bool = True
    remove_emojis: bool = True
    # U+FFFD and Latin combining accents left on their own (both sides).
    remove_stray_characters: bool = True
    normalize_extended_arabic_indic_digits: bool = True
    convert_western_digits: bool = True
    normalize_whitespace: bool = True
    # Every "%" / "\u066A" on a side is folded to that side's sign (None keeps
    # both as written).
    source_percent_sign: str | None = ASCII_PERCENT
    target_percent_sign: str | None = ARABIC_PERCENT
    # Franco: "," "?" ";" "." instead of their Arabic forms, 0-9 instead of
    # Arabic-Indic digits, and no tatweel or Arabic diacritics.
    normalize_source_symbols: bool = True
    # Egyptian: "،" "؟" "؛" instead of "," "?" ";" (outside URLs and emails).
    normalize_target_punctuation: bool = True

    def __post_init__(self) -> None:
        for sign in (self.source_percent_sign, self.target_percent_sign):
            if sign is not None and sign not in PERCENT_SIGNS:
                raise ValueError(f"unsupported percent sign: {sign!r}")


DEFAULT_CONFIG = NormalizationConfig()


# Lowercasing
def lowercase_franco(text: str) -> str:
    """Unicode-aware lowercasing (str.lower).

    Uncased characters (digits, Arabic, punctuation) are unaffected, so Franco
    numerals are preserved.
    """
    return text.lower()


# Emoji removal
_CLOSING_PUNCTUATION = set(".,!?؟،؛:;)]}»\"'…")


def remove_emojis(text: str) -> str:
    """Remove emoji sequences and every other pictograph.

    First the complete sequences recognized by the `emoji` package (which also
    classifies © ® ™ ♥ ♦ as emoji), then any remaining Unicode
    Extended_Pictographic character such as ★ ☐ ♪ ✎ (project decision, for
    consistency). Stray joiners and variation selectors are removed later by
    `normalize_whitespace`.

    Whitespace safety: one adjacent space goes with the emoji whenever it would
    otherwise be left dangling (before punctuation, a line break, the end of
    the text, another space, or after a line start), so the removal never
    introduces "  " or " !".
    """
    matches = [m for m in emoji.emoji_list(text) if m["emoji"] in emoji.EMOJI_DATA]
    result = _remove_spans(
        text, [(match["match_start"], match["match_end"]) for match in matches]
    )
    return _remove_spans(
        result, [match.span() for match in PICTOGRAPH_RE.finditer(result)]
    )


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    for span_start, span_end in reversed(spans):
        start, end = _widen_over_dangling_space(text, span_start, span_end)
        text = text[:start] + text[end:]
    return text


def _widen_over_dangling_space(text: str, start: int, end: int) -> tuple[int, int]:
    """Extend an emoji span over the one space its removal would leave behind."""
    left = text[start - 1] if start > 0 else "\n"
    right = text[end] if end < len(text) else "\n"
    if left == " " and (right in " \n" or right in _CLOSING_PUNCTUATION):
        return start - 1, end
    if right == " " and left == "\n":
        return start, end + 1
    return start, end


# Stray characters
_LATIN_WITH_ACCENTS_RE = re.compile(r"[A-Za-z][\u0300-\u036f]+")
_STRAY_CHARACTERS_RE = re.compile(f"[{REPLACEMENT_CHARACTER}\u0300-\u036f]")


def remove_stray_characters(text: str) -> str:
    """Remove U+FFFD and Latin combining accents left on their own.

    An accent written after a Latin letter is first composed with it
    (e + U+0301 -> é); whatever accent remains is removed. Arabic marks are
    never touched here.
    """
    text = _LATIN_WITH_ACCENTS_RE.sub(
        lambda match: unicodedata.normalize("NFC", match.group()), text
    )
    return _STRAY_CHARACTERS_RE.sub("", text)


# Digits
WESTERN_TO_ARABIC_INDIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
EXTENDED_TO_STANDARD_ARABIC_INDIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩")

# ASCII alphanumeric tokens, optionally joined by common separators.
_ALPHANUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*(?![A-Za-z0-9])"
)
_PROTECTED_SEGMENT_RES = [
    # Punctuation that ends a sentence after a URL is not part of the URL.
    re.compile(r"https?://\S+?(?=[.,!?;:،؟]*(?:\s|$))", re.IGNORECASE),
    re.compile(r"www\.\S+?(?=[.,!?;:،؟]*(?:\s|$))", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\w)@\w+"),
    # A hashtag needs a letter: "#185" is a number and is converted.
    re.compile(r"(?<!\w)#(?=\w*[^\W\d_])\w+"),
]
_WESTERN_DIGITS_RE = re.compile(r"[0-9]+")
_HAS_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def normalize_extended_arabic_indic_digits(text: str) -> str:
    """Convert ۰-۹ (U+06F0-U+06F9) to ٠-٩ (U+0660-U+0669)."""
    return text.translate(EXTENDED_TO_STANDARD_ARABIC_INDIC)


def _protected_spans(text: str) -> list[tuple[int, int]]:
    spans = [
        m.span()
        for m in _ALPHANUMERIC_TOKEN_RE.finditer(text)
        if _HAS_ASCII_LETTER_RE.search(m.group())
    ]
    for pattern in _PROTECTED_SEGMENT_RES:
        spans.extend(m.span() for m in pattern.finditer(text))
    return spans


def convert_western_digits(text: str) -> str:
    """Convert Western digit runs to Arabic-Indic.

    Digits inside ASCII alphanumeric tokens (H2O, COP27) and inside URLs,
    emails, handles and hashtags are left unchanged; Module 2 removes those
    Latin segments, and a post-condition there guarantees no Western digit
    survives in a kept target.
    """
    if not any("0" <= ch <= "9" for ch in text):
        return text
    protected = _protected_spans(text)
    out = []
    last = 0
    for match in _WESTERN_DIGITS_RE.finditer(text):
        start, end = match.span()
        out.append(text[last:start])
        if any(start >= ps and end <= pe for ps, pe in protected):
            out.append(match.group())
        else:
            out.append(match.group().translate(WESTERN_TO_ARABIC_INDIC))
        last = end
    out.append(text[last:])
    return "".join(out)


def normalize_egyptian_digits(text: str) -> str:
    return convert_western_digits(normalize_extended_arabic_indic_digits(text))


# Percent sign
def normalize_percent_sign(text: str, sign: str = ARABIC_PERCENT) -> str:
    """Fold both percent signs ("%" and the Arabic percent sign) to one sign.

    Signs inside URLs and emails (``%20``) are left unchanged, like digits in
    `convert_western_digits`, so Module 2 can still pair such a span with its
    copy on the other side.
    """
    if sign not in PERCENT_SIGNS:
        raise ValueError(f"unsupported percent sign: {sign!r}")
    other = ARABIC_PERCENT if sign == ASCII_PERCENT else ASCII_PERCENT
    return _replace_outside_protected(text, {other: sign})


def _replace_outside_protected(text: str, table: dict[str, str]) -> str:
    """Replace single characters, except inside URLs, emails, Latin tokens."""
    if not any(ch in text for ch in table):
        return text
    protected = _protected_spans(text)
    return "".join(
        table[ch]
        if ch in table and not any(start <= i < end for start, end in protected)
        else ch
        for i, ch in enumerate(text)
    )


# Punctuation, digits and tatweel per side
_SOURCE_SYMBOLS = str.maketrans(
    {
        **SOURCE_PUNCTUATION,
        **{chr(0x0660 + d): str(d) for d in range(10)},
        **{chr(0x06F0 + d): str(d) for d in range(10)},
        TATWEEL: None,
        **dict.fromkeys(ARABIC_MARKS),
    }
)


def normalize_source_symbols(text: str) -> str:
    """Franco: ، ؟ ؛ ٫ ٬ -> , ? ; . , ; Arabic-Indic digits -> 0-9;
    tatweel and Arabic diacritics / Quranic marks removed."""
    return text.translate(_SOURCE_SYMBOLS)


def normalize_target_punctuation(text: str) -> str:
    """Egyptian: , -> ، and ? -> ؟ and ; -> ؛ (also ٬ -> ، and ٫ -> .),
    outside URLs and emails.

    Dots are never changed, so decimals, dates, IP addresses and version
    numbers keep them: 3.5 -> ٣.٥, while 12,999 -> ١٢،٩٩٩.
    """
    return _replace_outside_protected(text, TARGET_PUNCTUATION)


def wrong_symbol_patterns(
    config: NormalizationConfig = DEFAULT_CONFIG,
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """Characters a normalized Franco / Egyptian text must not contain.

    Franco: Arabic punctuation, Arabic-Indic digits, tatweel, Arabic marks and
    the other percent sign. Egyptian: , ? ; and the Arabic number separators
    and the other percent sign. None when the side's rules are switched off.
    """
    source = ""
    if config.normalize_source_symbols:
        source += "".join(SOURCE_PUNCTUATION) + TATWEEL + ARABIC_MARKS
        source += "".join(chr(0x0660 + d) + chr(0x06F0 + d) for d in range(10))
    if config.source_percent_sign is not None:
        source += _other_percent_sign(config.source_percent_sign)
    target = ""
    if config.normalize_target_punctuation:
        target += "".join(TARGET_PUNCTUATION)
    if config.target_percent_sign is not None:
        target += _other_percent_sign(config.target_percent_sign)
    return (
        re.compile(f"[{re.escape(source)}]") if source else None,
        re.compile(f"[{re.escape(target)}]") if target else None,
    )


def _other_percent_sign(sign: str) -> str:
    return ARABIC_PERCENT if sign == ASCII_PERCENT else ASCII_PERCENT


# Whitespace
# Non-breaking and other Unicode spaces (and tab) become a plain space.
_SPACE_LIKE_RE = re.compile("[\t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
# Invisible format controls: zero-width space/non-joiner/joiner, LRM/RLM/ALM,
# bidi embeddings and isolates, word joiner, BOM, and variation selectors left
# over after emoji removal. They are unpredictable and carry no content.
_FORMAT_CONTROLS_RE = re.compile(
    "[\u061c\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufe0e\ufe0f\ufeff]"
)
_MULTI_SPACE_RE = re.compile(r" {2,}")
_LINE_EDGE_SPACES_RE = re.compile(r"^ +| +$", re.MULTILINE)


def normalize_whitespace(text: str) -> str:
    """Normalize horizontal whitespace; never touch line breaks or blank lines.

    - CRLF / CR -> LF
    - Unicode spaces and tabs -> " "; invisible format controls removed
    - runs of spaces collapsed; spaces at line edges removed
    - leading/trailing whitespace of the whole document stripped (the scorer
      strips them as well)
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACE_LIKE_RE.sub(" ", text)
    text = _FORMAT_CONTROLS_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _LINE_EDGE_SPACES_RE.sub("", text)
    return text.strip()


# Column pipelines
def transform_franco(text: str, config: NormalizationConfig = DEFAULT_CONFIG) -> str:
    """Module 1 for the Franco source. Also used verbatim at inference."""
    if config.lowercase_franco:
        text = lowercase_franco(text)
    if config.remove_emojis:
        text = remove_emojis(text)
    if config.remove_stray_characters:
        text = remove_stray_characters(text)
    if config.source_percent_sign is not None:
        text = normalize_percent_sign(text, config.source_percent_sign)
    if config.normalize_source_symbols:
        text = normalize_source_symbols(text)
    if config.normalize_whitespace:
        text = normalize_whitespace(text)
    return text


def transform_egyptian(text: str, config: NormalizationConfig = DEFAULT_CONFIG) -> str:
    """Module 1 for the Egyptian target."""
    if config.remove_emojis:
        text = remove_emojis(text)
    if config.remove_stray_characters:
        text = remove_stray_characters(text)
    if config.normalize_extended_arabic_indic_digits:
        text = normalize_extended_arabic_indic_digits(text)
    if config.convert_western_digits:
        text = convert_western_digits(text)
    if config.target_percent_sign is not None:
        text = normalize_percent_sign(text, config.target_percent_sign)
    if config.normalize_target_punctuation:
        text = normalize_target_punctuation(text)
    if config.normalize_whitespace:
        text = normalize_whitespace(text)
    return text
