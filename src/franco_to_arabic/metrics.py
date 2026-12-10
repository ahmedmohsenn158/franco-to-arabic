"""CER, WER and exact-match accuracy, following the TA's scoring rules.

Only leading/trailing whitespace is stripped. Everything else (diacritics,
tatweel, letter variants, punctuation, inner spaces, newlines) is compared as
is. Both a corpus-level CER (sum of edits / sum of reference lengths) and the
mean of per-document CERs are reported because the official aggregation is
not specified.
"""

from __future__ import annotations

from rapidfuzz.distance import Levenshtein


def _strip_outer_whitespace(
    predictions: list[str], references: list[str]
) -> tuple[list[str], list[str]]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in length")
    return [p.strip() for p in predictions], [r.strip() for r in references]


def character_edits(prediction: str, reference: str) -> int:
    """Levenshtein distance over characters."""
    return Levenshtein.distance(prediction, reference)


def word_edits(prediction: str, reference: str) -> int:
    """Levenshtein distance over whitespace-separated tokens."""
    return Levenshtein.distance(prediction.split(), reference.split())


def evaluate(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Corpus and per-document CER/WER plus exact match over document pairs."""
    preds, refs = _strip_outer_whitespace(predictions, references)
    char_edits = [character_edits(p, r) for p, r in zip(preds, refs, strict=True)]
    char_lens = [len(r) for r in refs]
    w_edits = [word_edits(p, r) for p, r in zip(preds, refs, strict=True)]
    w_lens = [len(r.split()) for r in refs]
    per_doc_cer = [e / max(1, n) for e, n in zip(char_edits, char_lens, strict=True)]
    per_doc_wer = [e / max(1, n) for e, n in zip(w_edits, w_lens, strict=True)]
    n = max(1, len(refs))
    return {
        "cer": sum(char_edits) / max(1, sum(char_lens)),
        "cer_mean_per_document": sum(per_doc_cer) / n,
        "wer": sum(w_edits) / max(1, sum(w_lens)),
        "wer_mean_per_document": sum(per_doc_wer) / n,
        "exact_match": sum(p == r for p, r in zip(preds, refs, strict=True)) / n,
        "documents": len(refs),
    }


def cer(predictions: list[str], references: list[str]) -> float:
    return evaluate(predictions, references)["cer"]


def wer(predictions: list[str], references: list[str]) -> float:
    return evaluate(predictions, references)["wer"]
