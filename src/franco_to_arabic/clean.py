"""Module 2: token-level paired cleaning of script contamination.

Rules:
* Latin-script runs in the Egyptian target (English words, acronyms, URLs,
  emails, handles, Latin hashtags) are removed together with the identical
  run in the Franco source.
* Arabic-script runs in the Franco source are removed together with the
  matching run in the Egyptian target.
* Runs of other scripts (Greek, Cyrillic, Hebrew, Devanagari, CJK, Japanese,
  Korean, Braille, ...) are removed together with the same run on the other side.
* After the deletions, a side must not contain a symbol of the other side
  (e.g. a "%" left in the target by a partly removed URL): the line is dropped.

Removal is anchored inside an aligned line pair whenever the document has the
same number of non-empty lines on both sides (88.5% of documents): a run is
removed only if it occurs the same number of times on both sides of the line,
and occurrences are paired in order. Anything that cannot be resolved this way
(mixed-script tokens, missing or ambiguous counterparts, over-reduced lines)
drops the line pair instead of guessing.

Documents whose line counts differ go through the same rules on the whole
document ("unaligned" path); any unresolved case excludes the document. Those
documents are used only for document-level evaluation, never as segments.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum

import regex

from .normalize import DEFAULT_CONFIG, NormalizationConfig, wrong_symbol_patterns
from .script_detection import (
    ARABIC_LETTER_RE,
    LATIN_LETTER_RE,
    OTHER_SCRIPT_CLASS,
    OTHER_SCRIPT_RE,
    TATWEEL,
    WESTERN_DIGIT_RE,
    TextSpan,
    arabic_lookup_key,
    extract_candidate_tokens,
    find_special_sequence_spans,
)
from .segment import join_layout, merge_gaps_after_drop, split_layout

# ---------------------------------------------------------------------------
# Thresholds and vocabularies
# ---------------------------------------------------------------------------

# A source whose letters are more than this share Arabic is not Franco input.
SOURCE_ARABIC_SHARE_LIMIT = 0.5
# A cleaned side must keep at least this share of its letters.
MIN_LETTER_RETENTION = 0.3


class Side(StrEnum):
    FRANCO = "franco"
    EGYPTIAN = "egyptian"


class LineStatus(StrEnum):
    KEPT_CLEAN = "kept_clean"
    KEPT_EDITED = "kept_edited"
    DROPPED = "dropped"


class DocumentStatus(StrEnum):
    ALIGNED = "aligned"  # cleaned line by line; usable for segments
    UNALIGNED = "unaligned"  # cleaned as a whole; document-level evaluation only
    EXCLUDED = "excluded"


LETTER_RE = regex.compile(r"\p{L}")
NUMBER_RE = regex.compile(r"\p{N}")
ALLOWED_DIGIT_RE = re.compile("[0-9" + chr(0x0660) + "-" + chr(0x0669) + "]")

# Gap allowed between two tokens of the same run: up to 3 non-word characters
# on the same line (spaces, hyphens, dots, commas, slashes ...).
# Brackets and quotes end a run, so a removed run never cuts a (...) pair in half.
RUN_GAP = r"[^\w\n()\[\]{}\"«»“”]{0,3}"
_RUN_GAP_RE = re.compile(RUN_GAP)

# Characters that belong to an Arabic word without being \w: harakat, Quranic
# marks and tatweel.
_ARABIC_ATTACHED_RANGES = ((0x064B, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06ED))
_ARABIC_ATTACHED = (
    "".join(
        f"{chr(lo)}-{chr(hi)}" if lo != hi else chr(lo)
        for lo, hi in _ARABIC_ATTACHED_RANGES
    )
    + TATWEEL
)
_ARABIC_ATTACHED_SET = frozenset(
    [chr(c) for lo, hi in _ARABIC_ATTACHED_RANGES for c in range(lo, hi + 1)]
    + [TATWEEL]
)

OPENING_PUNCTUATION = set("([{«“")
CLOSING_PUNCTUATION = set(".,!?;:)]}»”،؛؟…")
_EMPTY_PAIRS_RE = re.compile(r" ?(?:\(\s*\)|\[\s*\]|\{\s*\}|«\s*»|“\s*”|\"\s*\")")
_EDGE_SEPARATORS = set(":;,،؛|/-–—")
_MULTI_SPACE_RE = re.compile(r" {2,}")

# Prefix clitic written with tatweel right before a removed Latin run
# ("الـ RAM", "بالـ Btk", "لـ NHPA"): 1-4 Arabic letters + tatweel, standing alone.
_TARGET_CLITIC_RE = re.compile(
    r"(?<![^\s(\[\"'«])["
    + chr(0x0621)
    + "-"
    + chr(0x064A)
    + r"]{1,4}"
    + TATWEEL
    + r" *$"
)
# Its Franco counterpart ("el ram", "el-ram", "bel btk", "le nhpa").
_SOURCE_CLITIC_RE = re.compile(
    r"(?<![^\s(\[\"'])(?:w|f)?(?:el|al|il|l|le|li|lel|lil|ll|be|b|bel|bil|ka|k|ke)[ \-]*$",
    re.IGNORECASE,
)

Span = tuple[int, int]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class Edit:
    side: Side
    start: int  # offsets into the uncleaned line (aligned) or document
    end: int
    text: str
    rule: str
    confidence: str  # "exact" | "exact_clitic" | "lookup"
    pair: int  # edits with the same pair id were removed together


@dataclass
class PairResult:
    franco: str
    egyptian: str
    ok: bool
    reason: str | None
    edits: list[Edit] = field(default_factory=list)


@dataclass
class LineRecord:
    line_idx: int
    src_gap: int
    tgt_gap: int
    franco_original: str
    egyptian_original: str
    franco: str | None
    egyptian: str | None
    status: LineStatus
    reason: str | None


@dataclass
class DocumentResult:
    status: DocumentStatus
    reason: str | None
    franco: str | None
    egyptian: str | None
    lines: list[LineRecord] = field(default_factory=list)
    edits: list[tuple[int, Edit]] = field(default_factory=list)  # (line_idx, edit)


class OverlappingSpansError(ValueError):
    """Two deletion spans overlap, so the deletions are ambiguous."""


class _Unresolvable(Exception):
    """A pair cannot be cleaned reliably; ``reason`` is the audit code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# Letter statistics and document-level exclusion
# ---------------------------------------------------------------------------


def letter_count(text: str) -> int:
    """Unicode letters, excluding tatweel."""
    return len(LETTER_RE.findall(text)) - text.count(TATWEEL)


def document_exclusion_reason(franco: str, egyptian: str) -> str | None:
    """Reason to exclude the whole pair, or None.

    * source_arabic_only: every source letter is Arabic (tatweel allowed) and all
      numerals are 0-9 or ٠-٩ -> not a Franco input at all.
    * target_latin_only: every target letter is Latin -> no Arabic target.
    * source_mostly_arabic: more than half of the source letters are Arabic.
    """
    src_letters = letter_count(franco)
    src_arabic = len(ARABIC_LETTER_RE.findall(franco))
    if src_arabic > 0 and src_arabic == src_letters and _only_allowed_digits(franco):
        return "source_arabic_only"
    tgt_latin = len(LATIN_LETTER_RE.findall(egyptian))
    tgt_letters = len(LETTER_RE.findall(egyptian))
    if tgt_latin > 0 and tgt_latin == tgt_letters and _only_allowed_digits(egyptian):
        return "target_latin_only"
    if src_letters > 0 and src_arabic / src_letters > SOURCE_ARABIC_SHARE_LIMIT:
        return "source_mostly_arabic"
    return None


def _only_allowed_digits(text: str) -> bool:
    """All numerals are 0-9 or ٠-٩ (no other digit systems or number signs)."""
    return len(NUMBER_RE.findall(text)) == len(ALLOWED_DIGIT_RE.findall(text))


# ---------------------------------------------------------------------------
# Run extraction
# ---------------------------------------------------------------------------


@dataclass
class _Run:
    start: int
    end: int
    items: list[str]


def _group_runs(items: Iterable[TextSpan], text: str) -> list[_Run]:
    """Merge items separated only by a short non-word gap on the same line."""
    runs: list[_Run] = []
    for item in sorted(items, key=lambda x: x["start"]):
        if runs and _RUN_GAP_RE.fullmatch(text[runs[-1].end : item["start"]]):
            runs[-1].end = item["end"]
            runs[-1].items.append(item["text"])
        else:
            runs.append(_Run(item["start"], item["end"], [item["text"]]))
    return runs


def _runs_by_key(
    runs: list[_Run], key: Callable[[list[str]], tuple[str, ...]]
) -> dict[tuple[str, ...], list[_Run]]:
    grouped: dict[tuple[str, ...], list[_Run]] = {}
    for run in runs:
        grouped.setdefault(key(run.items), []).append(run)
    return grouped


def _longest_first(keys: Iterable[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Longest runs first so "Microsoft Word" is consumed before "Word"."""
    return sorted(keys, key=lambda k: (-len(k), -sum(map(len, k))))


def _latin_items(text: str) -> tuple[list[TextSpan], bool]:
    """Latin tokens + Latin special sequences of a target; flag mixed tokens."""
    tokens = extract_candidate_tokens(text)
    items: list[TextSpan] = [t for t in tokens if t["script"] == "latin"]
    items += [
        s
        for s in find_special_sequence_spans(text)
        if LATIN_LETTER_RE.search(s["text"])
    ]
    return items, any(t["script"] == "mixed" for t in tokens)


def _arabic_items(text: str) -> tuple[list[TextSpan], bool]:
    """Arabic tokens of a source; flag mixed tokens."""
    tokens = extract_candidate_tokens(text)
    items: list[TextSpan] = [t for t in tokens if t["script"] == "arabic"]
    return items, any(t["script"] == "mixed" for t in tokens)


# ---------------------------------------------------------------------------
# Counterpart search
# ---------------------------------------------------------------------------


def _overlaps(span: Span, taken: list[Span]) -> bool:
    return any(span[0] < end and span[1] > start for start, end in taken)


def _find_spans(pattern: re.Pattern[str], text: str, taken: list[Span]) -> list[Span]:
    return [m.span() for m in pattern.finditer(text) if not _overlaps(m.span(), taken)]


def _latin_run_pattern(items: list[str]) -> re.Pattern[str]:
    body = RUN_GAP.join(re.escape(item) for item in items)
    return re.compile(rf"(?<![^\W_]){body}(?![^\W_])", re.IGNORECASE)


def _other_script_run_pattern(items: list[str]) -> re.Pattern[str]:
    body = RUN_GAP.join(re.escape(item) for item in items)
    return re.compile(
        rf"(?<!{OTHER_SCRIPT_CLASS}){body}(?!{OTHER_SCRIPT_CLASS})", re.IGNORECASE
    )


def _arabic_run_pattern(items: list[str]) -> re.Pattern[str]:
    body = RUN_GAP.join(re.escape(item) for item in items)
    boundary = rf"[\w{_ARABIC_ATTACHED}]"
    return re.compile(rf"(?<!{boundary}){body}(?!{boundary})")


@dataclass(frozen=True)
class _LookupView:
    """Diacritic/tatweel-free, variant-folded text plus a map to the original."""

    text: str
    index: list[int]

    @classmethod
    def of(cls, text: str) -> _LookupView:
        chars: list[str] = []
        index: list[int] = []
        for i, ch in enumerate(text):
            folded = arabic_lookup_key(ch)
            if folded:
                chars.append(folded)
                index.append(i)
        return cls("".join(chars), index)


def _extend_over_marks(text: str, end: int) -> int:
    while end < len(text) and text[end] in _ARABIC_ATTACHED_SET:
        end += 1
    return end


def _find_lookup_spans(
    key: tuple[str, ...], egyptian: str, view: _LookupView, taken: list[Span]
) -> list[Span]:
    """Match a run through the lookup key; return spans in the original text."""
    pattern = _arabic_run_pattern([arabic_lookup_key(token) for token in key])
    spans = []
    for match in pattern.finditer(view.text):
        start = view.index[match.start()]
        end = _extend_over_marks(egyptian, view.index[match.end() - 1] + 1)
        if not _overlaps((start, end), taken):
            spans.append((start, end))
    return spans


# ---------------------------------------------------------------------------
# Deletion with local fix-ups
# ---------------------------------------------------------------------------


def _join(left: str, right: str) -> str:
    """Glue the text around a deletion with the right amount of space."""
    left = left.rstrip(" ")
    right = right.lstrip(" ")
    if not left or left.endswith("\n") or not right or right.startswith("\n"):
        return left + right
    if right[0] in CLOSING_PUNCTUATION or left[-1] in OPENING_PUNCTUATION:
        return left + right
    return left + " " + right


def apply_deletions(text: str, spans: list[Span]) -> str:
    """Delete spans and repair the whitespace/punctuation the deletion created."""
    if not spans:
        return text
    result = _delete_spans(text, spans)
    result = _remove_new_empty_pairs(text, result)
    return _strip_new_dangling_separators(text, result)


def _delete_spans(text: str, spans: list[Span]) -> str:
    ordered = sorted(spans)
    for (_, previous_end), (next_start, _) in itertools.pairwise(ordered):
        if next_start < previous_end:
            raise OverlappingSpansError("overlapping deletion spans")
    result = text
    for start, end in reversed(ordered):
        result = _join(result[:start], result[end:])
    return result


def _remove_new_empty_pairs(original: str, result: str) -> str:
    """Remove bracket/quote pairs left empty, only if the deletion emptied one."""
    if len(_EMPTY_PAIRS_RE.findall(result)) > len(_EMPTY_PAIRS_RE.findall(original)):
        return _EMPTY_PAIRS_RE.sub("", result)
    return result


def _strip_new_dangling_separators(original: str, result: str) -> str:
    """Strip separators left at a line edge, only if the deletion created them."""
    old_lines = original.split("\n")
    new_lines = result.split("\n")
    if len(old_lines) != len(new_lines):
        # Lines cannot be compared one to one; still never leave a space at a
        # line edge or a double space (Module 1 output has neither).
        return "\n".join(
            _MULTI_SPACE_RE.sub(" ", line).strip(" ") for line in new_lines
        )
    return "\n".join(
        _strip_line_edges(old, new)
        for old, new in zip(old_lines, new_lines, strict=True)
    )


def _strip_line_edges(old: str, new: str) -> str:
    new = _MULTI_SPACE_RE.sub(" ", new).strip(" ")
    old = old.strip(" ")
    if new and new[0] in _EDGE_SEPARATORS and (not old or old[0] != new[0]):
        new = new[1:].lstrip(" ")
    if new and new[-1] in _EDGE_SEPARATORS and (not old or old[-1] != new[-1]):
        new = new[:-1].rstrip(" ")
    return new


# ---------------------------------------------------------------------------
# Pair cleaning (one aligned line pair, or a whole unaligned document)
# ---------------------------------------------------------------------------


@dataclass
class _DeletionPlan:
    """Spans scheduled for deletion on both sides, recorded as paired edits."""

    franco: str
    egyptian: str
    edits: list[Edit] = field(default_factory=list)
    source_spans: list[Span] = field(default_factory=list)
    target_spans: list[Span] = field(default_factory=list)
    pairs: int = 0

    def add_pair(
        self,
        primary: Side,
        primary_span: Span,
        counterpart_span: Span,
        rule: str,
        confidence: str,
    ) -> None:
        """Schedule a span and its counterpart on the other side (primary first)."""
        self.pairs += 1
        counterpart = Side.FRANCO if primary is Side.EGYPTIAN else Side.EGYPTIAN
        for side, span, name in (
            (primary, primary_span, rule),
            (counterpart, counterpart_span, f"{rule}_counterpart"),
        ):
            text = self.franco if side is Side.FRANCO else self.egyptian
            start, end = span
            self.edits.append(
                Edit(side, start, end, text[start:end], name, confidence, self.pairs)
            )
            (self.source_spans if side is Side.FRANCO else self.target_spans).append(
                span
            )


def _pair_latin_runs(plan: _DeletionPlan) -> None:
    """Pair every Latin run of the target with the same run in the source."""
    items, has_mixed = _latin_items(plan.egyptian)
    if has_mixed:
        raise _Unresolvable("mixed_token_target")
    runs = _runs_by_key(
        _group_runs(items, plan.egyptian),
        key=lambda items: tuple(i.casefold() for i in items),
    )
    for key in _longest_first(runs):
        target_runs = runs[key]
        source_spans = _find_spans(
            _latin_run_pattern(list(key)), plan.franco, plan.source_spans
        )
        if not source_spans:
            raise _Unresolvable("latin_no_counterpart")
        if len(source_spans) != len(target_runs):
            raise _Unresolvable("latin_count_mismatch")
        for run, source_span in zip(target_runs, source_spans, strict=True):
            target_span, source_span, confidence = _absorb_clitics(
                plan, (run.start, run.end), source_span
            )
            plan.add_pair(
                Side.EGYPTIAN, target_span, source_span, "latin_run", confidence
            )


def _absorb_clitics(
    plan: _DeletionPlan, target: Span, source: Span
) -> tuple[Span, Span, str]:
    """Extend a Latin pair over a tatweel clitic ("الـ RAM") and its Franco "el".

    Without its noun the clitic is a fragment, so it goes with the run.
    """
    clitic = _TARGET_CLITIC_RE.search(plan.egyptian[: target[0]])
    if not clitic or _overlaps((clitic.start(), target[0]), plan.target_spans):
        return target, source, "exact"
    source_start = source[0]
    source_clitic = _SOURCE_CLITIC_RE.search(plan.franco[:source_start])
    if source_clitic and not _overlaps(
        (source_clitic.start(), source_start), plan.source_spans
    ):
        source_start = source_clitic.start()
    return (clitic.start(), target[1]), (source_start, source[1]), "exact_clitic"


def _pair_other_script_runs(plan: _DeletionPlan) -> None:
    """Pair every other-script run of the target with the same run in the source.

    Runs already scheduled by the Latin pass (e.g. "Φr" as one token) are
    skipped. Case is ignored because Module 1 lowercases the source ("φr").
    Other-script text left in the source is caught by the post-conditions.
    """
    items: list[TextSpan] = [
        {"text": match.group(), "start": match.start(), "end": match.end()}
        for match in OTHER_SCRIPT_RE.finditer(plan.egyptian)
        if not _overlaps(match.span(), plan.target_spans)
    ]
    runs = _runs_by_key(
        _group_runs(items, plan.egyptian),
        key=lambda items: tuple(i.casefold() for i in items),
    )
    for key in _longest_first(runs):
        target_runs = runs[key]
        source_spans = _find_spans(
            _other_script_run_pattern(list(key)), plan.franco, plan.source_spans
        )
        if not source_spans:
            raise _Unresolvable("other_script_no_counterpart")
        if len(source_spans) != len(target_runs):
            raise _Unresolvable("other_script_count_mismatch")
        for run, source_span in zip(target_runs, source_spans, strict=True):
            plan.add_pair(
                Side.EGYPTIAN,
                (run.start, run.end),
                source_span,
                "other_script_run",
                "exact",
            )


def _pair_arabic_runs(plan: _DeletionPlan) -> None:
    """Pair every Arabic run of the source with its occurrences in the target."""
    items, has_mixed = _arabic_items(plan.franco)
    if has_mixed:
        raise _Unresolvable("mixed_token_source")
    runs = _runs_by_key(_group_runs(items, plan.franco), key=tuple)
    view: _LookupView | None = None
    for key in _longest_first(runs):
        source_runs = runs[key]
        spans = _find_spans(
            _arabic_run_pattern(list(key)), plan.egyptian, plan.target_spans
        )
        confidence = "exact"
        if len(spans) != len(source_runs):
            view = view or _LookupView.of(plan.egyptian)
            spans = _find_lookup_spans(key, plan.egyptian, view, plan.target_spans)
            confidence = "lookup"
        if not spans:
            raise _Unresolvable("arabic_no_counterpart")
        if len(spans) != len(source_runs):
            raise _Unresolvable("arabic_count_mismatch")
        for run, target_span in zip(source_runs, spans, strict=True):
            plan.add_pair(
                Side.FRANCO, (run.start, run.end), target_span, "arabic_run", confidence
            )


# Characters a side must not contain after Module 1 (source, target).
SymbolRules = tuple[re.Pattern[str] | None, re.Pattern[str] | None]
DEFAULT_SYMBOL_RULES: SymbolRules = wrong_symbol_patterns(DEFAULT_CONFIG)


def _postcondition_failure(
    franco: str,
    egyptian: str,
    new_franco: str,
    new_egyptian: str,
    symbols: SymbolRules = DEFAULT_SYMBOL_RULES,
) -> str | None:
    """Reason the cleaned pair is unusable, or None."""
    if OTHER_SCRIPT_RE.search(new_franco) or OTHER_SCRIPT_RE.search(new_egyptian):
        return "residual_other_script"
    if ARABIC_LETTER_RE.search(new_franco):
        return "residual_arabic_source"
    if LATIN_LETTER_RE.search(new_egyptian):
        return "residual_latin_target"
    if WESTERN_DIGIT_RE.search(new_egyptian):
        return "residual_western_digit_target"
    source_symbols, target_symbols = symbols
    if source_symbols and source_symbols.search(new_franco):
        return "residual_wrong_symbol_source"
    if target_symbols and target_symbols.search(new_egyptian):
        return "residual_wrong_symbol_target"
    for before, after in ((franco, new_franco), (egyptian, new_egyptian)):
        kept = letter_count(after)
        if kept == 0 or kept < MIN_LETTER_RETENTION * letter_count(before):
            return "over_reduced"
    return None


def clean_pair(
    franco: str, egyptian: str, symbols: SymbolRules = DEFAULT_SYMBOL_RULES
) -> PairResult:
    """Remove paired Latin-in-target and Arabic-in-source runs.

    Returns ok=False with a reason when the pair cannot be cleaned reliably.
    """
    has_latin_target = LATIN_LETTER_RE.search(egyptian) is not None
    has_arabic_source = ARABIC_LETTER_RE.search(franco) is not None
    has_digits_target = WESTERN_DIGIT_RE.search(egyptian) is not None
    has_other_script = bool(
        OTHER_SCRIPT_RE.search(franco) or OTHER_SCRIPT_RE.search(egyptian)
    )
    if not (
        has_latin_target or has_arabic_source or has_digits_target or has_other_script
    ):
        return PairResult(franco, egyptian, ok=True, reason=None)

    plan = _DeletionPlan(franco, egyptian)
    try:
        if has_latin_target:
            _pair_latin_runs(plan)
        if has_arabic_source:
            _pair_arabic_runs(plan)
        if has_other_script:
            _pair_other_script_runs(plan)
        new_franco = apply_deletions(franco, plan.source_spans)
        new_egyptian = apply_deletions(egyptian, plan.target_spans)
    except _Unresolvable as failure:
        return PairResult(franco, egyptian, ok=False, reason=failure.reason)
    except OverlappingSpansError:
        return PairResult(franco, egyptian, ok=False, reason="overlapping_edits")

    failure_reason = _postcondition_failure(
        franco, egyptian, new_franco, new_egyptian, symbols
    )
    if failure_reason:
        return PairResult(franco, egyptian, ok=False, reason=failure_reason)
    return PairResult(new_franco, new_egyptian, ok=True, reason=None, edits=plan.edits)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def _excluded(
    reason: str,
    lines: list[LineRecord] | None = None,
    edits: list[tuple[int, Edit]] | None = None,
) -> DocumentResult:
    return DocumentResult(
        DocumentStatus.EXCLUDED, reason, None, None, lines or [], edits or []
    )


def _drop_emptied_lines(original: str, cleaned: str) -> str:
    """Remove lines that had letters before cleaning and have none after."""
    old_lines = original.split("\n")
    new_lines = cleaned.split("\n")
    if len(old_lines) != len(new_lines):
        return cleaned
    kept: list[str] = []
    for old, new in zip(old_lines, new_lines, strict=True):
        if letter_count(old) > 0 and letter_count(new) == 0:
            # Avoid leaving two blank lines where one paragraph used to be.
            if kept and not kept[-1].strip():
                kept.pop()
            continue
        kept.append(new)
    return "\n".join(kept).strip()


def _clean_unaligned(
    franco: str, egyptian: str, symbols: SymbolRules
) -> DocumentResult:
    """Whole-document path: any unresolved case excludes the document."""
    result = clean_pair(franco, egyptian, symbols)
    if not result.ok:
        return _excluded(f"unaligned_{result.reason}")
    new_franco = _drop_emptied_lines(franco, result.franco)
    new_egyptian = _drop_emptied_lines(egyptian, result.egyptian)
    if not new_franco or not new_egyptian:
        return _excluded("unaligned_empty_after_cleaning")
    return DocumentResult(
        DocumentStatus.UNALIGNED,
        None,
        new_franco,
        new_egyptian,
        edits=[(-1, edit) for edit in result.edits],
    )


def _clean_line(
    index: int,
    source: str,
    target: str,
    src_gap: int,
    tgt_gap: int,
    symbols: SymbolRules,
) -> tuple[LineRecord, list[Edit]]:
    result = clean_pair(source, target, symbols)
    if not result.ok:
        record = LineRecord(
            index,
            src_gap,
            tgt_gap,
            source,
            target,
            None,
            None,
            LineStatus.DROPPED,
            result.reason,
        )
        return record, []
    status = LineStatus.KEPT_EDITED if result.edits else LineStatus.KEPT_CLEAN
    record = LineRecord(
        index,
        src_gap,
        tgt_gap,
        source,
        target,
        result.franco,
        result.egyptian,
        status,
        None,
    )
    return record, result.edits


def _clean_aligned(
    src_lines: list[str],
    src_gaps: list[int],
    tgt_lines: list[str],
    tgt_gaps: list[int],
    symbols: SymbolRules,
) -> DocumentResult:
    """Line-pair path: unresolvable line pairs are dropped, not the document."""
    records: list[LineRecord] = []
    edits: list[tuple[int, Edit]] = []
    for index, (source, target) in enumerate(zip(src_lines, tgt_lines, strict=True)):
        record, line_edits = _clean_line(
            index, source, target, src_gaps[index], tgt_gaps[index], symbols
        )
        records.append(record)
        edits.extend((index, edit) for edit in line_edits)

    keep = [record.status != LineStatus.DROPPED for record in records]
    if not any(keep):
        return _excluded("all_lines_dropped", lines=records, edits=edits)
    kept = [record for record in records if record.status != LineStatus.DROPPED]
    new_franco = join_layout(
        [r.franco for r in kept], merge_gaps_after_drop(src_gaps, keep)
    )
    new_egyptian = join_layout(
        [r.egyptian for r in kept], merge_gaps_after_drop(tgt_gaps, keep)
    )
    return DocumentResult(
        DocumentStatus.ALIGNED, None, new_franco, new_egyptian, records, edits
    )


def clean_document(
    franco: str, egyptian: str, config: NormalizationConfig = DEFAULT_CONFIG
) -> DocumentResult:
    """Clean one Module 1 document pair.

    ``config`` is the Module 1 configuration the texts were normalized with; it
    decides which symbols must not be left on each side after the deletions.
    """
    symbols = (
        DEFAULT_SYMBOL_RULES
        if config == DEFAULT_CONFIG
        else wrong_symbol_patterns(config)
    )
    reason = document_exclusion_reason(franco, egyptian)
    if reason:
        return _excluded(reason)
    src_lines, src_gaps = split_layout(franco)
    tgt_lines, tgt_gaps = split_layout(egyptian)
    if not src_lines or not tgt_lines:
        return _excluded("empty_side")
    if len(src_lines) != len(tgt_lines):
        return _clean_unaligned(franco, egyptian, symbols)
    return _clean_aligned(src_lines, src_gaps, tgt_lines, tgt_gaps, symbols)
