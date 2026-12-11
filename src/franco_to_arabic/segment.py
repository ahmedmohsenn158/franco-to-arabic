"""Line layout, sentence segmentation and document reassembly.

Training uses aligned line pairs (and sentence pairs for long lines). The
hidden test set contains whole documents, so inference splits a document into
the same units, translates them, and reassembles the output with a blank-line
layout predicted from the source layout.

Two lengths matter:
- DEFAULT_MAX_UNIT_CHARS: a line longer than this is cut into sentences.
- DEFAULT_MAX_INPUT_CHARS: the longest input the models take. Longer training
  segments are dropped (stage 3); a longer test unit is cut at the last space
  before the limit, translated in pieces and joined back with that space.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

# Lines longer than this are cut into sentences (training and inference).
DEFAULT_MAX_UNIT_CHARS = 400
# The longest model input, in source characters.
DEFAULT_MAX_INPUT_CHARS = 512


class SegmentLevel(StrEnum):
    LINE = "line"  # a whole aligned line pair
    SENTENCE = "sentence"  # one sentence of a long line split on both sides
    LONG_LINE = "long_line"  # a long line that could not be split consistently


# ---------------------------------------------------------------------------
# Line layout
# ---------------------------------------------------------------------------


def split_layout(text: str) -> tuple[list[str], list[int]]:
    """Split a document into non-empty lines and the blank-line gap before each.

    gaps[i] is the number of blank lines between non-empty line i-1 and line i
    (gaps[0] counts leading blank lines; normalized documents have none).
    Trailing blank lines are dropped.
    """
    lines: list[str] = []
    gaps: list[int] = []
    blank = 0
    for raw in text.split("\n"):
        if raw.strip():
            lines.append(raw)
            gaps.append(blank)
            blank = 0
        else:
            blank += 1
    return lines, gaps


def join_layout(lines: list[str], gaps: list[int]) -> str:
    """Inverse of split_layout (leading gap ignored)."""
    parts: list[str] = []
    for i, (line, gap) in enumerate(zip(lines, gaps, strict=True)):
        if i > 0:
            parts.append("\n" * (gap + 1))
        parts.append(line)
    return "".join(parts)


def merge_gaps_after_drop(gaps: list[int], keep: list[bool]) -> list[int]:
    """Gaps for the kept lines when some lines are removed.

    A removed line's preceding gap is merged into the next kept line's gap by
    taking the maximum, so removing a paragraph never glues two paragraphs.
    """
    merged: list[int] = []
    pending = 0
    for gap, kept in zip(gaps, keep, strict=True):
        pending = max(pending, gap)
        if kept:
            merged.append(pending)
            pending = 0
    if merged:
        merged[0] = 0
    return merged


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

# A sentence ends with . ! ? ؟ or … (possibly repeated) followed by spaces.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟…])( +)")


def split_sentences(line: str) -> tuple[list[str], list[str]]:
    """Return (sentences, separators); len(separators) == len(sentences) - 1."""
    pieces = _SENTENCE_SPLIT_RE.split(line)
    sentences = pieces[0::2]
    separators = pieces[1::2]
    # A line ending in "!  " leaves an empty last piece (cannot happen after
    # normalization, but stay safe).
    if sentences and not sentences[-1]:
        sentences.pop()
        if separators:
            separators.pop()
    return sentences, separators


def segment_line_pair(
    src: str, tgt: str, max_chars: int = DEFAULT_MAX_UNIT_CHARS
) -> list[tuple[str, str, SegmentLevel]]:
    """Split an aligned line pair into training segments.

    Long lines are split into sentences only when both sides have the same
    number of sentences; otherwise the line is kept whole as a LONG_LINE.
    """
    if len(src) <= max_chars:
        return [(src, tgt, SegmentLevel.LINE)]
    src_sentences, _ = split_sentences(src)
    tgt_sentences, _ = split_sentences(tgt)
    if len(src_sentences) == len(tgt_sentences) and len(src_sentences) > 1:
        return [
            (s, t, SegmentLevel.SENTENCE)
            for s, t in zip(src_sentences, tgt_sentences, strict=True)
        ]
    return [(src, tgt, SegmentLevel.LONG_LINE)]


# ---------------------------------------------------------------------------
# Inference plan and reassembly
# ---------------------------------------------------------------------------


@dataclass
class DocumentPlan:
    """How a source document was cut into model inputs."""

    gaps: list[int]
    # For each non-empty line: its sentence units and the separators between them.
    units: list[list[str]] = field(default_factory=list)
    separators: list[list[str]] = field(default_factory=list)

    @property
    def flat_units(self) -> list[str]:
        """All model inputs of the document, in order."""
        return [unit for line_units in self.units for unit in line_units]


def plan_document(
    text: str,
    max_chars: int = DEFAULT_MAX_UNIT_CHARS,
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
) -> DocumentPlan:
    """Cut a normalized source document into translation units."""
    lines, gaps = split_layout(text)
    plan = DocumentPlan(gaps=gaps)
    for line in lines:
        units, separators = _line_units(line, max_chars, max_input_chars)
        plan.units.append(units)
        plan.separators.append(separators)
    return plan


def _line_units(
    line: str, max_chars: int, max_input_chars: int
) -> tuple[list[str], list[str]]:
    """A short line is one unit; a long line is cut into its sentences.

    Any unit still longer than max_input_chars is cut into pieces.
    """
    units, separators = [line], []
    if len(line) > max_chars:
        sentences, sentence_separators = split_sentences(line)
        if len(sentences) > 1:
            units, separators = sentences, sentence_separators
    pieces: list[str] = []
    piece_separators: list[str] = []
    for index, unit in enumerate(units):
        if index > 0:
            piece_separators.append(separators[index - 1])
        chunks, chunk_separators = split_long_unit(unit, max_input_chars)
        pieces.extend(chunks)
        piece_separators.extend(chunk_separators)
    return pieces, piece_separators


# A cut prefers the last space after , ; : and falls back to the last space.
_CLAUSE_BREAK_RE = re.compile(r"(?<=[,;:])( +)")
_SPACE_RE = re.compile(r"( +)")


def split_long_unit(text: str, max_chars: int) -> tuple[list[str], list[str]]:
    """Cut a unit longer than max_chars into pieces of at most max_chars.

    Each cut is at the last space after a comma, semicolon or colon that keeps
    the piece within the limit, else at the last space, else (one huge word)
    exactly at the limit. Returns (pieces, separators) like split_sentences, so
    "".join of the interleaved lists gives the text back.
    """
    pieces: list[str] = []
    separators: list[str] = []
    rest = text
    while len(rest) > max_chars:
        cut = _last_break(rest, max_chars)
        if cut is None:
            pieces.append(rest[:max_chars])
            separators.append("")
            rest = rest[max_chars:]
            continue
        start, end = cut
        pieces.append(rest[:start])
        separators.append(rest[start:end])
        rest = rest[end:]
    pieces.append(rest)
    return pieces, separators


def _last_break(text: str, max_chars: int) -> tuple[int, int] | None:
    """(start, end) of the best whitespace run to cut at, or None."""
    for pattern in (_CLAUSE_BREAK_RE, _SPACE_RE):
        breaks = [
            match.span()
            for match in pattern.finditer(text, 1, max_chars + 1)
            if 0 < match.start() <= max_chars
        ]
        if breaks:
            return breaks[-1]
    return None


def map_gaps(gaps: list[int], gap_map: dict[int, int] | None) -> list[int]:
    """Predict target blank-line gaps from source gaps (identity by default).

    A gap size missing from the map uses the mapping of the largest known gap.
    """
    if not gap_map:
        return list(gaps)
    fallback = gap_map[max(gap_map)]
    return [gap_map.get(gap, fallback) for gap in gaps]


def reassemble(
    plan: DocumentPlan,
    predictions: list[str],
    gap_map: dict[int, int] | None = None,
) -> str:
    """Rebuild a target document from per-unit predictions (in flat order)."""
    if len(predictions) != len(plan.flat_units):
        raise ValueError(
            f"expected {len(plan.flat_units)} predictions, got {len(predictions)}"
        )
    remaining = iter(predictions)
    lines = [
        _join_units([next(remaining).strip() for _ in units], separators)
        for units, separators in zip(plan.units, plan.separators, strict=True)
    ]
    return join_layout(lines, map_gaps(plan.gaps, gap_map))


def _join_units(units: list[str], separators: list[str]) -> str:
    """Rejoin the units of one line with their original separators."""
    pieces = [units[0]]
    for separator, unit in zip(separators, units[1:], strict=True):
        pieces.extend((separator, unit))
    return "".join(pieces)
