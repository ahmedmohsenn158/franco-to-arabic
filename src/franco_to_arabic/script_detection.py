"""Unicode script detection and script-aware tokenization.

Ported from notebook 05 (sections 4, 5 and the corrected diacritic-aware
tokenizer). These helpers never modify text: they classify characters and
return spans with offsets into the string they were given.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TypedDict

from .unicode_ranges import (
    EXTENDED_PICTOGRAPHIC_RANGES,
    LATIN_SCRIPT_RANGES,
    OTHER_SCRIPTS_RANGES,
)

# Character ranges

# Arabic letters only (marks, digits, punctuation and tatweel are excluded).
ARABIC_LETTER_RANGES: list[tuple[int, int]] = [
    (0x0621, 0x063A),
    (0x0641, 0x064A),
    (0x066E, 0x066F),
    (0x0671, 0x06D3),
    (0x06D5, 0x06D5),
    (0x06E5, 0x06E6),
    (0x06EE, 0x06EF),
    (0x06FA, 0x06FC),
    (0x06FF, 0x06FF),
    (0x0750, 0x077F),
    (0x0870, 0x088E),
    (0x08A0, 0x08C9),
    (0xFB50, 0xFD3D),
    (0xFD50, 0xFD8F),
    (0xFD92, 0xFDC7),
    (0xFDF0, 0xFDFB),
    (0xFE80, 0xFEFC),
]

# ASCII and extended Latin letters (from the EDA; completed below).
_EDA_LATIN_LETTER_RANGES: list[tuple[int, int]] = [
    (0x0041, 0x005A),
    (0x0061, 0x007A),
    (0x00C0, 0x00D6),
    (0x00D8, 0x00F6),
    (0x00F8, 0x02B8),
    (0x1D00, 0x1D25),
    (0x1D2C, 0x1D5C),
    (0x1D62, 0x1D65),
    (0x1D6B, 0x1D77),
    (0x1D79, 0x1D9A),
    (0x1E00, 0x1EFF),
    (0x2C60, 0x2C7F),
    (0xA720, 0xA7FF),
    (0xAB30, 0xAB6F),
]

# Scripts unrelated to the task (investigated in notebook 3; completed below).
_EDA_OTHER_SCRIPT_RANGES: list[tuple[int, int]] = [
    (0x0370, 0x03FF),
    (0x1F00, 0x1FFF),  # Greek
    (0x0400, 0x052F),  # Cyrillic
    (0x0590, 0x05FF),  # Hebrew
    (0x0900, 0x097F),  # Devanagari
    (0x1100, 0x11FF),
    (0x3130, 0x318F),
    (0xAC00, 0xD7AF),  # Korean
    (0x3040, 0x30FF),  # Japanese Kana
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),  # CJK
    (0x0530, 0x058F),  # Armenian
    (0x0700, 0x074F),  # Syriac
    (0x0780, 0x07FF),  # Thaana, NKo
    (0x0980, 0x0DFF),  # Bengali ... Sinhala (other Indic scripts)
    (0x0E00, 0x0EFF),  # Thai, Lao
    (0x0F00, 0x0FFF),  # Tibetan
    (0x1000, 0x10FF),  # Myanmar, Georgian
    (0x1200, 0x139F),  # Ethiopic
    (0x13A0, 0x13FF),  # Cherokee
    (0x1400, 0x16FF),  # Canadian syllabics, Ogham, Runic
    (0x1780, 0x18AF),  # Khmer, Mongolian
    (0x2C00, 0x2C5F),  # Glagolitic
    (0x2C80, 0x2CFF),  # Coptic
    (0x2D00, 0x2DDF),  # Georgian and Ethiopic supplements
    (0x3001, 0x303F),  # CJK punctuation (。、「」)
    (0x3190, 0x33FF),  # Kanbun, CJK strokes, enclosed and compatibility CJK
    (0x4DC0, 0x4DFF),  # Yijing hexagrams
    (0xA000, 0xA4CF),  # Yi
    (0xFF01, 0xFFEF),  # Fullwidth and halfwidth forms (Ｘ, ，, ｶ)
    (0x10900, 0x1091F),  # Phoenician
    (0x12000, 0x1247F),  # Cuneiform
    (0x1D400, 0x1D7FF),  # Mathematical letters (𝑉, 𝘘)
]


def merge_ranges(*range_lists: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union of inclusive code-point ranges, sorted and merged."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(r for ranges in range_lists for r in ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def subtract_ranges(
    ranges: list[tuple[int, int]], removed: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Code points in ``ranges`` but not in ``removed`` (inclusive ranges)."""
    result = []
    for start, end in merge_ranges(ranges):
        for cut_start, cut_end in merge_ranges(removed):
            if cut_end < start or cut_start > end:
                continue
            if cut_start > start:
                result.append((start, cut_start - 1))
            start = cut_end + 1
            if start > end:
                break
        if start <= end:
            result.append((start, end))
    return result


# Every Unicode Latin-script character counts as Latin (º ª, Roman numerals
# Ⅱ, superscript ⁿ, fullwidth Ａ), plus the EDA ranges.
LATIN_LETTER_RANGES = merge_ranges(_EDA_LATIN_LETTER_RANGES, LATIN_SCRIPT_RANGES)
# Every script that is not Latin, Arabic, Common or Inherited (Braille, Gothic,
# rare Cyrillic blocks ...), plus the EDA ranges (CJK punctuation, fullwidth
# forms, mathematical letters). The TA confirmed none of them is in the test set.
OTHER_SCRIPT_RANGES = subtract_ranges(
    merge_ranges(_EDA_OTHER_SCRIPT_RANGES, OTHER_SCRIPTS_RANGES), LATIN_LETTER_RANGES
)
# Emoji and pictographs (★ ☐ ♪ ✎), removed from both sides in Module 1.
PICTOGRAPH_RANGES = EXTENDED_PICTOGRAPHIC_RANGES

# Arabic harakat / Quranic marks and Latin combining diacritics. They belong to
# the preceding base character and must never split a token.
COMBINING_MARKS = "\u0300-\u036f\u064b-\u065f\u0670\u06d6-\u06ed"
ARABIC_DIACRITICS_RE = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed]")
TATWEEL = "\u0640"


_ASTRAL_START = 0x10000


def _class_body(ranges: list[tuple[int, int]]) -> str:
    return "".join(
        re.escape(chr(start))
        if start == end
        else f"{re.escape(chr(start))}-{re.escape(chr(end))}"
        for start, end in ranges
    )


def build_character_class(ranges: list[tuple[int, int]]) -> str:
    """Build a regex atom that matches one character of the code-point ranges.

    Python's `re` checks a class quickly (one bitmap lookup) only when every
    character is below U+10000; with characters above it, each character is
    compared with every range. So ranges above U+FFFF go into a second class
    that is only tried, behind a cheap lookahead, for such characters. The
    atom always matches exactly one character (usable in lookbehinds).
    """
    bmp = [(s, min(e, _ASTRAL_START - 1)) for s, e in ranges if s < _ASTRAL_START]
    astral = [(max(s, _ASTRAL_START), e) for s, e in ranges if e >= _ASTRAL_START]
    if not astral:
        return f"[{_class_body(bmp)}]"
    astral_class = f"(?=[\U00010000-\U0010ffff])[{_class_body(astral)}]"
    if not bmp:
        return f"(?:{astral_class})"
    return f"(?:[{_class_body(bmp)}]|{astral_class})"


ARABIC_LETTER_CLASS = build_character_class(ARABIC_LETTER_RANGES)
LATIN_LETTER_CLASS = build_character_class(LATIN_LETTER_RANGES)
OTHER_SCRIPT_CLASS = build_character_class(OTHER_SCRIPT_RANGES)
PICTOGRAPH_CLASS = build_character_class(PICTOGRAPH_RANGES)

# Any character of the Arabic blocks: letters, diacritics, Quranic marks,
# punctuation (، ؛ ؟), digits, tatweel and presentation forms.
ARABIC_BLOCK_RANGES: list[tuple[int, int]] = [
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x0870, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
]
ARABIC_BLOCK_RE = re.compile(build_character_class(ARABIC_BLOCK_RANGES))
PICTOGRAPH_RE = re.compile(PICTOGRAPH_CLASS)

ARABIC_LETTER_RE = re.compile(ARABIC_LETTER_CLASS)
LATIN_LETTER_RE = re.compile(LATIN_LETTER_CLASS)
OTHER_SCRIPT_RE = re.compile(OTHER_SCRIPT_CLASS + "+")
WESTERN_DIGIT_RE = re.compile(r"[0-9]")


def polars_character_class(ranges: list[tuple[int, int]]) -> str:
    """Same class as build_character_class, in Polars/Rust \\x{...} syntax."""
    parts = []
    for start, end in ranges:
        if start == end:
            parts.append(f"\\x{{{start:04X}}}")
        else:
            parts.append(f"\\x{{{start:04X}}}-\\x{{{end:04X}}}")
    return "[" + "".join(parts) + "]"


POLARS_ARABIC_LETTER = polars_character_class(ARABIC_LETTER_RANGES)
POLARS_LATIN_LETTER = polars_character_class(LATIN_LETTER_RANGES)


# Token records


class TextSpan(TypedDict):
    text: str
    start: int
    end: int


class SpecialSequence(TextSpan):
    type: str  # "url" | "email" | "hashtag" | "handle"


class CandidateToken(TextSpan):
    script: str  # "arabic" | "latin" | "mixed"
    comparison_key: str
    contains_digit: bool


# Tokenization

# One word character followed by its combining marks. The group is repeated as
# a unit so a diacritic can never end a token early ("بِس" stays one token).
_TOKEN_UNIT = rf"(?:[^\W_][{COMBINING_MARKS}]*)"
WORD_TOKEN_RE = re.compile(_TOKEN_UNIT + r"+(?:[-'’]" + _TOKEN_UNIT + r"+)*")

# URL trailing punctuation is excluded from the URL span.
SPECIAL_SEQUENCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "url": re.compile(
        r"(?i)\b(?:https?://|www\.)[^\s<>()]+?(?=[.,!?;:]?(?:\s|$|[)\]}]))"
    ),
    "email": re.compile(r"(?i)(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Z]{2,}(?!\w)"),
    # A hashtag needs a letter: "#185" is a number, not a hashtag.
    "hashtag": re.compile(r"(?<!\w)#(?=\w*[^\W\d_])\w+"),
    "handle": re.compile(r"(?<!\w)@[\w.]+"),
}


def _overlaps_any(start: int, end: int, spans: list[SpecialSequence]) -> bool:
    return any(start < span["end"] and end > span["start"] for span in spans)


def contains_arabic_letter(text: str) -> bool:
    return ARABIC_LETTER_RE.search(text) is not None


def contains_latin_letter(text: str) -> bool:
    return LATIN_LETTER_RE.search(text) is not None


def contains_other_script(text: str) -> bool:
    return OTHER_SCRIPT_RE.search(text) is not None


def find_special_sequence_spans(text: str) -> list[SpecialSequence]:
    """Find URLs, emails, hashtags and handles; earlier patterns win overlaps."""
    detected: list[SpecialSequence] = []
    for sequence_type, pattern in SPECIAL_SEQUENCE_PATTERNS.items():
        for match in pattern.finditer(text):
            start, end = match.span()
            if not _overlaps_any(start, end, detected):
                detected.append(
                    SpecialSequence(
                        type=sequence_type, text=match.group(), start=start, end=end
                    )
                )
    return sorted(detected, key=lambda item: item["start"])


def classify_token(token: str) -> str | None:
    """Return 'arabic', 'latin', 'mixed' or None (no Arabic/Latin letters)."""
    has_arabic = contains_arabic_letter(token)
    has_latin = contains_latin_letter(token)
    if has_arabic and has_latin:
        return "mixed"
    if has_arabic:
        return "arabic"
    if has_latin:
        return "latin"
    return None


def extract_candidate_tokens(text: str) -> list[CandidateToken]:
    """Extract Arabic, Latin and mixed-script word tokens with offsets.

    Tokens overlapping a special sequence (URL, email, ...) are skipped so their
    internal pieces are not treated as words. Numeric-only tokens are ignored.
    """
    special_spans = find_special_sequence_spans(text)
    candidates: list[CandidateToken] = []
    for match in WORD_TOKEN_RE.finditer(text):
        start, end = match.span()
        if _overlaps_any(start, end, special_spans):
            continue
        token = match.group()
        script = classify_token(token)
        if script is None:
            continue
        candidates.append(
            CandidateToken(
                text=token,
                start=start,
                end=end,
                script=script,
                comparison_key=comparison_key(token, script),
                contains_digit=any(ch.isdigit() for ch in token),
            )
        )
    return candidates


def comparison_key(token: str, script: str) -> str:
    """Matching key; the original token is never changed."""
    normalized = unicodedata.normalize("NFC", token)
    return normalized.casefold() if script in {"latin", "special"} else normalized


# Lookup-only normalization for Arabic matching (never applied to output text).
_ARABIC_LOOKUP_TABLE = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", TATWEEL: None}
)


def arabic_lookup_key(text: str) -> str:
    """Strip diacritics/tatweel and fold alef/yaa/taa-marbuta variants."""
    return ARABIC_DIACRITICS_RE.sub("", unicodedata.normalize("NFC", text)).translate(
        _ARABIC_LOOKUP_TABLE
    )
