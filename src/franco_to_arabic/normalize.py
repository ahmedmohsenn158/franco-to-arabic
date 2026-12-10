"""Module 1: deterministic normalization of Franco sources and Egyptian targets.

The same `transform_franco` runs on the training data and on the hidden test
inputs, so the model always sees identically normalized text.

Franco:   lowercase -> emoji removal -> whitespace normalization
Egyptian: emoji removal -> extended Arabic-Indic digits -> Western digits
          -> percent sign folding -> whitespace normalization

Deliberately NOT changed: Franco numerals (2, 3, 5, 6, 7, 8, 9 are letters),
Arabic diacritics, tatweel, letter variants (أ/إ/آ/ا, ى/ي, ة/ه), punctuation
(including repeated runs) and line/paragraph structure. CER is computed on the
raw reference, so the model must reproduce all of them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import emoji

# Percent signs (ASCII and Arabic); see NormalizationConfig.percent_sign.
ASCII_PERCENT = "%"
ARABIC_PERCENT = chr(0x066A)
PERCENT_SIGNS = (ASCII_PERCENT, ARABIC_PERCENT)


# Configuration
@dataclass(frozen=True)
class NormalizationConfig:
    lowercase_franco: bool = True
    remove_emojis: bool = True
    normalize_extended_arabic_indic_digits: bool = True
    convert_western_digits: bool = True
    normalize_whitespace: bool = True
    # Target percent sign: every "%" / "\u066A" is folded to this one sign so
    # the model sees a single convention ("%" is the majority in the corpus and
    # what a plain 0-9 -> Arabic-Indic digit mapping leaves in place). Use
    # "\u066A" if the TA confirms the test set uses the Arabic sign, or None to
    # keep both signs as written.
    percent_sign: str | None = ASCII_PERCENT

    def __post_init__(self) -> None:
        if self.percent_sign is not None and self.percent_sign not in PERCENT_SIGNS:
            raise ValueError(f"unsupported percent sign: {self.percent_sign!r}")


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
    """Remove complete emoji sequences recognized by the `emoji` package.

    The `emoji` package also classifies text symbols such as © ® ™ ♥ ♦ as
    emoji; they are removed too (project decision). Only complete sequences
    are removed here; stray joiners and variation selectors are removed later
    by `normalize_whitespace`.

    Whitespace safety: one adjacent space goes with the emoji whenever it would
    otherwise be left dangling (before punctuation, a line break, the end of
    the text, another space, or after a line start), so the removal never
    introduces "  " or " !".
    """
    matches = [m for m in emoji.emoji_list(text) if m["emoji"] in emoji.EMOJI_DATA]
    result = text
    for match in reversed(matches):
        start, end = _widen_over_dangling_space(
            result, match["match_start"], match["match_end"]
        )
        result = result[:start] + result[end:]
    return result


def _widen_over_dangling_space(text: str, start: int, end: int) -> tuple[int, int]:
    """Extend an emoji span over the one space its removal would leave behind."""
    left = text[start - 1] if start > 0 else "\n"
    right = text[end] if end < len(text) else "\n"
    if left == " " and (right in " \n" or right in _CLOSING_PUNCTUATION):
        return start - 1, end
    if right == " " and left == "\n":
        return start, end + 1
    return start, end


# Digits
WESTERN_TO_ARABIC_INDIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
EXTENDED_TO_STANDARD_ARABIC_INDIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩")

# ASCII alphanumeric tokens, optionally joined by common separators.
_ALPHANUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*(?![A-Za-z0-9])"
)
_PROTECTED_SEGMENT_RES = [
    re.compile(r"https?://[^\s]+", re.IGNORECASE),
    re.compile(r"www\.[^\s]+", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\w)@\w+"),
    re.compile(r"(?<!\w)#\w+"),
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
def normalize_percent_sign(text: str, sign: str = ASCII_PERCENT) -> str:
    """Fold both percent signs ("%" and the Arabic percent sign) to one sign."""
    if sign not in PERCENT_SIGNS:
        raise ValueError(f"unsupported percent sign: {sign!r}")
    other = ARABIC_PERCENT if sign == ASCII_PERCENT else ASCII_PERCENT
    return text.replace(other, sign)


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
    if config.normalize_whitespace:
        text = normalize_whitespace(text)
    return text


def transform_egyptian(text: str, config: NormalizationConfig = DEFAULT_CONFIG) -> str:
    """Module 1 for the Egyptian target."""
    if config.remove_emojis:
        text = remove_emojis(text)
    if config.normalize_extended_arabic_indic_digits:
        text = normalize_extended_arabic_indic_digits(text)
    if config.convert_western_digits:
        text = convert_western_digits(text)
    if config.percent_sign is not None:
        text = normalize_percent_sign(text, config.percent_sign)
    if config.normalize_whitespace:
        text = normalize_whitespace(text)
    return text
