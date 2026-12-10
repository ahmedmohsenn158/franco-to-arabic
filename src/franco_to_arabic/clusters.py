"""Module 3 cluster audit (TA note 6): flag rare, inconsistent special cases.

Each flag marks a segment whose target does something the source does not
predict. Rare flagged clusters are dropped from the *training* segments only;
dev sets keep them because they mirror the test distribution.
"""

from __future__ import annotations

import collections
import re

_INDIC = "".join(chr(0x0660 + i) for i in range(10))
_INDIC_TO_WESTERN = str.maketrans(_INDIC, "0123456789")

# A number in Franco, not glued to letters (so "3la", "7aga", "el2" are skipped).
_SRC_NUMBER_RE = re.compile(r"(?<![\w'’])\d+(?:[.,/:]\d+)*(?![\w'’])")
_TGT_DIGIT_RUN_RE = re.compile(f"[{_INDIC}]+")
# Leading list marker: "3. ", "12) ".
_SRC_LIST_MARKER_RE = re.compile(r"^\s*(\d+)[.)]\s")
_TGT_LIST_MARKER_RE = re.compile(f"^\\s*[{_INDIC}]+[.)]")
# Number-separator-number, capturing the spacing around the separator.
_SRC_SEPARATOR_RE = re.compile(r"\d( *)([/\-–])( *)(?=\d)")
_TGT_SEPARATOR_RE = re.compile(f"[{_INDIC}]( *)([/\\-–])( *)(?=[{_INDIC}])")

CLUSTER_FLAGS = ("number_as_word", "list_marker_dropped", "separator_spacing_mismatch")


def _separator_signature(pattern: re.Pattern[str], text: str) -> collections.Counter:
    return collections.Counter(
        (sep, bool(before), bool(after)) for before, sep, after in pattern.findall(text)
    )


def cluster_flags(src: str, tgt: str) -> dict[str, bool]:
    """Flags for one aligned (Franco, Egyptian) segment after Modules 1-2."""
    list_marker = _SRC_LIST_MARKER_RE.match(src)
    list_marker_dropped = bool(list_marker) and not _TGT_LIST_MARKER_RE.match(tgt)
    body = src[list_marker.end() :] if list_marker else src

    target_runs = {
        run.translate(_INDIC_TO_WESTERN) for run in _TGT_DIGIT_RUN_RE.findall(tgt)
    }
    number_as_word = any(
        run not in target_runs
        for match in _SRC_NUMBER_RE.finditer(body)
        for run in re.findall(r"\d+", match.group())
    )

    return {
        "number_as_word": number_as_word,
        "list_marker_dropped": list_marker_dropped,
        "separator_spacing_mismatch": _separator_signature(_SRC_SEPARATOR_RE, src)
        != _separator_signature(_TGT_SEPARATOR_RE, tgt),
    }
