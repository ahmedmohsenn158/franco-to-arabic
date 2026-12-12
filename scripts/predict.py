"""Write a Kaggle submission (ID, Egyptian) for a test file with ID and Franco columns.

    python scripts/predict.py --checkpoint artifacts/checkpoints/m2_char/best.pt \
        --input data/raw/test.csv --output artifacts/predictions/submission.csv

Give several checkpoints to combine them into an ensemble.  The input may be .csv or .parquet.  Each Franco document goes through the same
path as training: Module 1 normalization, unit splitting, the model, reassembly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from franco_to_arabic.training import setup_logging
from franco_to_arabic.training.evaluation import predict_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--checkpoint",
        required=True,
        nargs="+",
        help="one checkpoint, or several to combine into an ensemble",
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs="+",
        help="ensemble weights, one per checkpoint (default: equal)",
    )
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-chars", type=int, default=40_000)
    p.add_argument("--beam", type=int, default=1, help="beam size (1 = greedy)")
    p.add_argument(
        "--length-penalty",
        type=float,
        default=1.0,
        help="GNMT alpha; 0 ranks hypotheses by raw log-probability",
    )
    p.add_argument(
        "--max-unit-chars",
        type=int,
        help="cut lines longer than this into sentences (default 400, as in training)",
    )
    p.add_argument("--target-column", default="Egyptian")
    args = p.parse_args()
    setup_logging()
    predict_file(
        args.checkpoint,
        args.input,
        args.output,
        device=args.device,
        batch_chars=args.batch_chars,
        beam=args.beam,
        length_penalty=args.length_penalty,
        max_unit_chars=args.max_unit_chars,
        weights=args.weights,
        target_column=args.target_column,
    )


if __name__ == "__main__":
    main()
