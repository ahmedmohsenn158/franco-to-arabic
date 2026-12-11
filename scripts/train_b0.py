"""Fit baseline B0 on train and score B0 and B0+ctx on dev_select documents (CPU).

    python scripts/train_b0.py                  # full training set, about 10-20 minutes
    python scripts/train_b0.py --limit 200000   # quick check on the first 200k segments

Writes artifacts/checkpoints/b0/b0.joblib and, for each variant, artifacts/runs/<b0 |
b0_ctx>/{config.json, dev_select_metrics.json, dev_select_predictions.parquet}, so
scripts/summarize_runs.py lists the baselines next to the neural runs.  It needs no
GPU and can run while the GPU queue trains.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl
from loguru import logger

from franco_to_arabic.baseline import B0Baseline
from franco_to_arabic.features.ngrams import CharNgramWordFeaturizer
from franco_to_arabic.metrics import evaluate
from franco_to_arabic.pipeline import load_gap_map
from franco_to_arabic.training import setup_logging

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--train", default="data/processed/train_segments.parquet")
    p.add_argument("--dev", default="data/processed/dev_select_documents.parquet")
    p.add_argument("--gap-map", default="data/processed/gap_map.json")
    p.add_argument(
        "--featurizer", default="artifacts/features/char_ngram/featurizer.joblib"
    )
    p.add_argument("--checkpoints", default="artifacts/checkpoints")
    p.add_argument("--runs", default="artifacts/runs")
    p.add_argument("--limit", type=int, help="use only the first N training segments")
    p.add_argument("--dev-limit", type=int, help="score only the first N dev documents")
    p.add_argument("--no-context", action="store_true", help="skip B0+ctx")
    args = p.parse_args()
    setup_logging()

    start = time.time()
    featurizer = CharNgramWordFeaturizer.load(args.featurizer)
    model = B0Baseline(featurizer, context=not args.no_context).fit(
        args.train, limit=args.limit
    )
    fit_seconds = round(time.time() - start, 1)
    model.save(Path(args.checkpoints) / "b0" / "b0.joblib")
    logger.info("B0 fitted in {:.0f} s", fit_seconds)

    gap_map = load_gap_map(args.gap_map) if Path(args.gap_map).exists() else None
    dev = pl.read_parquet(args.dev, columns=["ID", "Franco_clean", "Egyptian_clean"])
    if args.dev_limit:
        dev = dev.head(args.dev_limit)
    stem = Path(args.dev).stem.replace("_documents", "")

    variants = [("b0", False)] + ([] if args.no_context else [("b0_ctx", True)])
    for name, use_context in variants:
        model.use_context = use_context
        t0 = time.time()
        predictions = model.translate_documents(
            dev["Franco_clean"].to_list(), gap_map, progress=True, desc=name
        )
        metrics = evaluate(predictions, dev["Egyptian_clean"].to_list())
        metrics.update(seconds=round(time.time() - t0, 1), fit_seconds=fit_seconds)
        run = Path(args.runs) / name
        run.mkdir(parents=True, exist_ok=True)
        config = {
            "name": name,
            "representation": "char_ngram",
            "model": {"type": "b0", "embedding": "tfidf", "context": use_context},
            "train": {"limit": args.limit},
            "stats": model.stats,
        }
        (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (run / f"{stem}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        dev.select("ID", pl.col("Egyptian_clean").alias("Egyptian")).with_columns(
            pl.Series("prediction", predictions)
        ).write_parquet(run / f"{stem}_predictions.parquet")
        logger.info(
            "{} on {}: CER {:.4f}, WER {:.4f}, exact {:.3f}",
            name,
            stem,
            metrics["cer"],
            metrics["wer"],
            metrics["exact_match"],
        )
    subprocess_summary()


def subprocess_summary() -> None:
    import subprocess

    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "summarize_runs.py")],
        cwd=ROOT,
        check=False,
    )


if __name__ == "__main__":
    main()
