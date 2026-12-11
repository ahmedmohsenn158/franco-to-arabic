"""Fit every feature representation on the training segments and report on dev_select.

    uv run python scripts/build_features.py                # full build (~10 min)
    uv run python scripts/build_features.py --skip-subword # char + word + n-grams only

Outputs (small, safe to commit; no training text is stored except vocabularies):
    artifacts/features/char/{src,tgt}/          character vocabularies
    artifacts/features/word/{src,tgt}/          top-K word vocabularies
    artifacts/features/subword_<k>k/{src,tgt}/  SentencePiece BPE models
    artifacts/features/char_ngram/featurizer.joblib
    artifacts/features/feature_report.{json,md}

Everything is fitted on train_segments.parquet only; dev_select is used for the
report.  The build is deterministic for a given processed dataset and seed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from franco_to_arabic.features import (
    UNK_ID,
    CharTokenizer,
    SubwordTokenizer,
    WordTokenizer,
)
from franco_to_arabic.features.ngrams import CharNgramWordFeaturizer
from franco_to_arabic.features.tokenizers import (
    SOURCE_SENTENCEPIECE_OPTIONS,
    SPACE_MARK,
    UNK_SPACED,
    WORD_TOKEN_PATTERN,
)
from franco_to_arabic.metrics import cer

SIDES = {"src": "Franco", "tgt": "Egyptian"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("artifacts/features"))
    p.add_argument("--word-vocab-size", type=int, default=50_000)
    p.add_argument("--word-min-freq", type=int, default=2)
    p.add_argument("--subword-sizes", type=int, nargs="*", default=[2_000, 8_000])
    p.add_argument("--subword-sample", type=int, default=1_000_000)
    p.add_argument("--ngram-max-features", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=454)
    p.add_argument("--skip-subword", action="store_true")
    return p.parse_args()


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def char_counts(texts: list[str], chunk: int = 200_000) -> Counter:
    counts: Counter = Counter()
    for start in range(0, len(texts), chunk):
        counts.update("".join(texts[start : start + chunk]))
    return counts


def word_counts(path: Path, column: str) -> Counter:
    """Same tokens as tokenizers.word_tokens, counted by polars in streaming mode."""
    frame = (
        pl.scan_parquet(path)
        .select(
            (pl.lit(" ") + pl.col(column))
            .str.extract_all(WORD_TOKEN_PATTERN)
            .alias(column)
        )
        .explode(column)
        .drop_nulls()
        .select(pl.col(column).str.replace(r"^ ", SPACE_MARK))
        .group_by(column)
        .len()
        .collect(engine="streaming")
    )
    return Counter(dict(zip(frame[column].to_list(), frame["len"].to_list())))


def length_stats(lengths: list[int]) -> dict[str, float]:
    a = np.asarray(lengths)
    return {
        "mean": round(float(a.mean()), 1),
        "p50": int(np.percentile(a, 50)),
        "p95": int(np.percentile(a, 95)),
        "p99": int(np.percentile(a, 99)),
        "max": int(a.max()),
    }


def evaluate_tokenizer(tok, texts: list[str], is_target: bool) -> dict:
    encoded = [tok.encode(t) for t in texts]
    n_tokens = sum(map(len, encoded))
    n_chars = sum(map(len, texts))
    unk_ids = {UNK_ID}
    if isinstance(tok, WordTokenizer):
        unk_ids.add(tok.vocab.id(UNK_SPACED))
    unk = sum(1 for ids in encoded for i in ids if i in unk_ids)
    report = {
        "vocab_size": len(tok),
        "unk_token_rate": round(unk / max(n_tokens, 1), 6),
        "chars_per_token": round(n_chars / max(n_tokens, 1), 3),
        "segment_length_tokens": length_stats([len(ids) for ids in encoded]),
    }
    if is_target:
        decoded = [tok.decode(ids) for ids in encoded]
        # CER of a perfect model limited by this output vocabulary (<unk> -> "").
        report["oracle_cer"] = round(cer(decoded, texts), 6)
        report["exact_round_trip"] = round(
            float(np.mean([d == t for d, t in zip(decoded, texts)])), 6
        )
    return report


def word_coverage_curve(train: Counter, dev: Counter, sizes: list[int]) -> dict:
    ranked = [t for t, _ in train.most_common()]
    total = sum(dev.values())
    curve = {}
    for k in sizes:
        top = set(ranked[:k])
        curve[str(k)] = round(sum(c for t, c in dev.items() if t in top) / total, 4)
    return curve


def main() -> None:
    args = parse_args()
    t0 = time.time()
    train_path = args.processed_dir / "train_segments.parquet"
    dev_path = args.processed_dir / "dev_select_segments.parquet"
    train = pl.read_parquet(train_path, columns=list(SIDES.values()))
    dev = pl.read_parquet(dev_path, columns=list(SIDES.values()))
    log(f"train {train.height:,} segments, dev_select {dev.height:,}", t0)
    out = args.out
    report: dict = {
        "train_segments": train.height,
        "dev_select_segments": dev.height,
        "seed": args.seed,
        "representations": {},
    }

    def add(name: str, side: str, tok, texts: list[str]) -> None:
        tok.save(out / name / side)
        report["representations"].setdefault(name, {})[side] = evaluate_tokenizer(
            tok, texts, side == "tgt"
        )

    dev_texts = {side: dev[col].to_list() for side, col in SIDES.items()}
    word_train_counts: dict[str, Counter] = {}
    for side, col in SIDES.items():
        texts = train[col].to_list()
        chars = CharTokenizer.from_counts(char_counts(texts))
        add("char", side, chars, dev_texts[side])
        log(f"char/{side}: {len(chars)} symbols", t0)
        del texts

        counts = word_counts(train_path, col)
        word_train_counts[side] = counts
        words = WordTokenizer.from_counts(
            counts, max_size=args.word_vocab_size, min_freq=args.word_min_freq
        )
        add("word", side, words, dev_texts[side])
        dev_counts = word_counts(dev_path, col)
        report["representations"]["word"][side] |= {
            "train_types": len(counts),
            "train_singletons": sum(1 for c in counts.values() if c == 1),
            "dev_oov_token_rate": round(
                sum(c for t, c in dev_counts.items() if t not in counts)
                / sum(dev_counts.values()),
                6,
            ),
            "dev_token_coverage_by_top_k": word_coverage_curve(
                counts, dev_counts, [10_000, 30_000, 50_000, 100_000, 200_000]
            ),
        }
        log(f"word/{side}: {len(words):,} of {len(counts):,} types", t0)

    # Character n-gram TF-IDF over Franco word types (letters/digits only).
    types = [
        t.removeprefix(SPACE_MARK)
        for t, c in word_train_counts["src"].items()
        if c >= 2 and t.removeprefix(SPACE_MARK)[:1].isalnum()
    ]
    types = sorted(set(types))
    ngrams = CharNgramWordFeaturizer(max_features=args.ngram_max_features).fit(types)
    if hasattr(ngrams.vectorizer, "stop_words_"):
        del ngrams.vectorizer.stop_words_  # large and only needed for introspection
    (out / "char_ngram").mkdir(parents=True, exist_ok=True)
    ngrams.save(out / "char_ngram" / "featurizer.joblib")
    report["representations"]["char_ngram"] = {
        "fitted_on_word_types": len(types),
        "ngram_range": list(ngrams.vectorizer.ngram_range),
        "word_dim": ngrams.word_dim,
        "context_words_each_side": ngrams.context,
        "dim_with_context": ngrams.dim,
    }
    log(f"char_ngram: {ngrams.word_dim:,} n-grams from {len(types):,} word types", t0)

    if not args.skip_subword:
        sample = train.sample(
            min(args.subword_sample, train.height), seed=args.seed, shuffle=True
        )
        for size in args.subword_sizes:
            name = f"subword_{size // 1000}k"
            for side, col in SIDES.items():
                options = SOURCE_SENTENCEPIECE_OPTIONS if side == "src" else {}
                tok = SubwordTokenizer.fit(
                    sample[col].to_list(), vocab_size=size, **options
                )
                add(name, side, tok, dev_texts[side])
                log(f"{name}/{side}: trained", t0)

    # No timings in the report: a rebuild on any machine gives identical files.
    (out / "feature_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    (out / "feature_report.md").write_text(
        render_markdown(report), encoding="utf-8", newline="\n"
    )
    log(f"wrote {out / 'feature_report.json'}", t0)


def _pct(value: float | None, digits: int) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def render_markdown(report: dict) -> str:
    lines = [
        "# Feature report (fitted on train, measured on dev_select)",
        "",
        (
            f"Train segments: {report['train_segments']:,}. "
            f"Dev_select segments: {report['dev_select_segments']:,}."
        ),
        "",
        (
            "| Representation | Side | Vocab | Unknown tokens | Chars/token "
            "| Length p50/p95/p99/max | Oracle CER | Exact round trip |"
        ),
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for name, sides in report["representations"].items():
        for side in ("src", "tgt"):
            r = sides.get(side) if isinstance(sides, dict) else None
            if not isinstance(r, dict) or "vocab_size" not in r:
                continue
            s = r["segment_length_tokens"]
            lines.append(
                f"| {name} | {side} | {r['vocab_size']:,} | {r['unk_token_rate']:.4%} "
                f"| {r['chars_per_token']} | {s['p50']}/{s['p95']}/{s['p99']}/{s['max']} "
                f"| {_pct(r.get('oracle_cer'), 4)} "
                f"| {_pct(r.get('exact_round_trip'), 2)} |"
            )
    lines += ["", "## Word coverage of dev tokens by the top-K train words", ""]
    lines += ["| Side | Types | Singletons | Dev OOV tokens | Top-K coverage |"]
    lines += ["|---|---:|---:|---:|---|"]
    for side in ("src", "tgt"):
        w = report["representations"]["word"][side]
        curve = ", ".join(
            f"{int(k) // 1000}k {v:.1%}"
            for k, v in w["dev_token_coverage_by_top_k"].items()
        )
        lines.append(
            f"| {side} | {w['train_types']:,} | {w['train_singletons']:,} "
            f"| {w['dev_oov_token_rate']:.2%} | {curve} |"
        )
    ng = report["representations"]["char_ngram"]
    lines += [
        "",
        (
            f"Char n-gram TF-IDF: {ng['word_dim']:,} n-grams (n = {ng['ngram_range']}) "
            f"from {ng['fitted_on_word_types']:,} Franco word types; with "
            f"{ng['context_words_each_side']} context word(s) each side the vector has "
            f"{ng['dim_with_context']:,} dimensions."
        ),
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
