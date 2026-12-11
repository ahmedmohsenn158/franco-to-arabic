"""Score a checkpoint on whole documents (default: dev_select).

    python scripts/evaluate.py --checkpoint artifacts/checkpoints/m1_char/best.pt
    python scripts/evaluate.py --checkpoint ... --documents data/processed/dev_final_documents.parquet

Writes <split>_predictions.parquet and <split>_metrics.json next to the run's logs.
Score dev_final only once, for the final system.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from franco_to_arabic.training import setup_logging
from franco_to_arabic.training.checkpoint import load_checkpoint
from franco_to_arabic.training.evaluation import evaluate_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--documents", default="data/processed/dev_select_documents.parquet")
    p.add_argument("--out", help="output folder (default: the run folder)")
    p.add_argument("--limit", type=int, help="only the first N documents")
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
    args = p.parse_args()
    setup_logging()
    config = load_checkpoint(args.checkpoint)["config"]
    out = args.out or str(Path(config["output"]["runs"]) / config["name"])
    evaluate_checkpoint(
        args.checkpoint,
        args.documents,
        out,
        limit=args.limit,
        device=args.device,
        batch_chars=args.batch_chars,
        beam=args.beam,
        length_penalty=args.length_penalty,
        max_unit_chars=args.max_unit_chars,
    )


if __name__ == "__main__":
    main()
