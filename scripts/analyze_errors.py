"""Break a run's dev CER down by where the errors come from.

    python scripts/analyze_errors.py --run artifacts/runs/m1_char
    python scripts/analyze_errors.py --run artifacts/runs/m1_char --run artifacts/runs/b0

Reads <run>/dev_select_predictions.parquet (written at the end of training) and the
dev documents, and prints, for each run:
  - how much CER is left after ignoring spelling variants (أ/إ/آ/ا, ى/ي, ة/ه,
    diacritics, tatweel), spaces, punctuation and line breaks: the share of errors
    that are writing-convention choices rather than wrong letters;
  - substitutions vs insertions vs deletions, and the most common confusions;
  - CER by line length and by position inside long lines (attention drift shows up
    as more errors near the end of long lines), and by document status;
  - documents with runaway output (much longer or shorter than the reference).
Prints only aggregate numbers and character pairs, no document text.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl
from rapidfuzz.distance import Levenshtein

DIACRITICS = re.compile("[ً-ٰٟۖ-ۭ]")
SPELLING = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ـ": None}
)
PUNCT = re.compile(r"[^\w\s]")
LOOP = re.compile(r"(.{4,30}?)\1{3,}", re.DOTALL)


def spelling(text: str) -> str:
    return DIACRITICS.sub("", text).translate(SPELLING)


def corpus_cer(preds: list[str], refs: list[str], f=lambda s: s) -> float:
    """Edits after applying f to both sides, over the *raw* reference length, so the
    rows of the table below share one denominator and can be compared."""
    edits = total = 0
    for p, r in zip(preds, refs):
        edits += Levenshtein.distance(f(p.strip()), f(r.strip()))
        total += len(r.strip())
    return edits / max(total, 1)


def name_of(ch: str) -> str:
    return {" ": "␣", "\n": "⏎"}.get(ch, ch)


def analyze(run: Path, docs: pl.DataFrame, name: str = "dev_select") -> None:
    pred = pl.read_parquet(run / f"{name}_predictions.parquet")
    frame = pred.join(docs, on="ID", how="left")
    refs = [r.strip() for r in frame["Egyptian"].to_list()]
    preds = [p.strip() for p in frame["prediction"].to_list()]
    total_chars = sum(len(r) for r in refs)
    print(
        f"\n=== {run.name} ({name}): {len(refs):,} documents, {total_chars:,} reference characters"
    )

    base = corpus_cer(preds, refs)
    rows = [
        ("as scored (raw)", base),
        ("ignoring spelling variants", corpus_cer(preds, refs, spelling)),
        (
            "... and punctuation",
            corpus_cer(preds, refs, lambda s: PUNCT.sub("", spelling(s))),
        ),
        (
            "... and all whitespace",
            corpus_cer(
                preds, refs, lambda s: re.sub(r"\s+", "", PUNCT.sub("", spelling(s)))
            ),
        ),
    ]
    print("\nCER after removing one kind of difference at a time (cumulative):")
    for label, value in rows:
        print(
            f"  {label:32s} {value:.4f}  ({value / base:.0%} of the raw errors remain)"
        )

    ops: Counter = Counter()
    confusions: Counter = Counter()
    inserted: Counter = Counter()
    deleted: Counter = Counter()
    by_line_len: dict[str, list[int]] = {}
    position = [0] * 5
    position_chars = [0] * 5
    per_doc = []
    for p, r in zip(preds, refs):
        edits = Levenshtein.editops(r, p)  # r -> p
        per_doc.append((len(edits), len(r), len(p)))
        for op in edits:
            ops[op.tag] += 1
            if op.tag == "replace":
                confusions[(r[op.src_pos], p[op.dest_pos])] += 1
            elif op.tag == "insert":
                inserted[p[op.dest_pos]] += 1
            else:
                deleted[r[op.src_pos]] += 1
        p_lines, r_lines = p.split("\n"), r.split("\n")
        if len(p_lines) != len(r_lines):
            continue
        for pl_, rl in zip(p_lines, r_lines):
            if not rl:
                continue
            bucket = (
                "<50"
                if len(rl) < 50
                else "50-149"
                if len(rl) < 150
                else "150-299"
                if len(rl) < 300
                else "300-499"
                if len(rl) < 500
                else "500+"
            )
            line_ops = Levenshtein.editops(rl, pl_)
            stats = by_line_len.setdefault(bucket, [0, 0, 0])
            stats[0] += len(line_ops)
            stats[1] += len(rl)
            stats[2] += 1
            if len(rl) >= 150:
                for op in line_ops:
                    q = min(4, op.src_pos * 5 // len(rl))
                    position[q] += 1
                for q in range(5):
                    position_chars[q] += len(rl) // 5

    n_ops = sum(ops.values())
    print(
        f"\nEdit types: {n_ops:,} edits = "
        + ", ".join(f"{k} {v / n_ops:.0%}" for k, v in ops.most_common())
        + "  (insert = extra character in the prediction, delete = missing one)"
    )
    print("\nTop 25 substitutions (reference -> prediction, share of all edits):")
    for (a, b), c in confusions.most_common(25):
        print(f"  {name_of(a)} -> {name_of(b)}  {c:>8,}  {c / n_ops:.1%}")
    print(
        "\nTop 12 missing characters:  "
        + "  ".join(
            f"{name_of(ch)} {c / n_ops:.1%}" for ch, c in deleted.most_common(12)
        )
    )
    print(
        "Top 12 extra characters:    "
        + "  ".join(
            f"{name_of(ch)} {c / n_ops:.1%}" for ch, c in inserted.most_common(12)
        )
    )

    print("\nCER by reference line length (documents whose line counts match):")
    for bucket in ("<50", "50-149", "150-299", "300-499", "500+"):
        if bucket in by_line_len:
            e, c, n = by_line_len[bucket]
            print(
                f"  {bucket:>8s} chars: CER {e / max(c, 1):.4f}  ({n:,} lines, {c / total_chars:.0%} of characters)"
            )
    if sum(position_chars):
        print("CER by position inside lines of 150+ characters (fifths of the line):")
        print(
            "  "
            + "  ".join(
                f"{i * 20}-{i * 20 + 20}%: {position[i] / max(position_chars[i], 1):.4f}"
                for i in range(5)
            )
        )

    edits_total = sum(e for e, _, _ in per_doc)
    ratio = [lp / max(lr, 1) for _, lr, lp in per_doc]
    statuses = (
        frame["status"].to_list() if "status" in frame.columns else [""] * len(refs)
    )
    bad = [i for i, (e, lr, _) in enumerate(per_doc) if e / max(lr, 1) > 0.3]
    print("\nRunaway length:")
    for label, test in (
        ("prediction <70% of the reference", lambda x: x < 0.7),
        ("prediction >130% of the reference", lambda x: x > 1.3),
    ):
        idx = [i for i, x in enumerate(ratio) if test(x)]
        kinds = Counter(statuses[i] for i in idx)
        print(
            f"  {label}: {len(idx):,} docs, "
            f"{sum(per_doc[i][0] for i in idx) / edits_total:.1%} of all edits"
            + (
                f"  ({', '.join(f'{k} {v}' for k, v in kinds.most_common())})"
                if idx
                else ""
            )
        )
    loops = [
        i
        for i, (p, r) in enumerate(zip(preds, refs))
        if (m := LOOP.search(p)) and m.group(0) not in r
    ]
    print(
        f"  outputs with a loop (4-30 characters repeated 4+ times, not in the "
        f"reference): {len(loops):,} docs, "
        f"{sum(per_doc[i][0] for i in loops) / edits_total:.1%} of all edits"
    )
    print(
        f"Documents with CER > 0.30: {len(bad):,} docs, "
        f"{sum(per_doc[i][0] for i in bad) / edits_total:.1%} of all edits"
    )
    line_mismatch = sum(
        1 for p, r in zip(preds, refs) if p.count("\n") != r.count("\n")
    )
    print(f"Line count differs from the reference: {line_mismatch:,} docs")

    if "status" in frame.columns:
        print("\nBy document status:")
        for status in frame["status"].unique().sort().to_list():
            idx = [i for i, s in enumerate(frame["status"].to_list()) if s == status]
            e = sum(per_doc[i][0] for i in idx)
            c = sum(per_doc[i][1] for i in idx)
            print(
                f"  {status:>10s}: {len(idx):,} docs, CER {e / max(c, 1):.4f}, "
                f"{e / edits_total:.1%} of all edits"
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--run", action="append", required=True, help="run folder (repeatable)"
    )
    p.add_argument("--documents", default="data/processed/dev_select_documents.parquet")
    p.add_argument(
        "--predictions",
        default="dev_select",
        help="which <name>_predictions.parquet to read, e.g. dev_select_first1000_beam5",
    )
    args = p.parse_args()
    # Windows uses cp1252 for redirected output, which can't encode Arabic.
    sys.stdout.reconfigure(encoding="utf-8")
    docs = pl.read_parquet(args.documents, columns=["ID", "status", "n_dropped"])
    for run in args.run:
        analyze(Path(run), docs, args.predictions)


if __name__ == "__main__":
    main()
