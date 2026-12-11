"""Train one model from a YAML config, then score its best checkpoint on dev_select.

    python scripts/train.py --config configs/m1_char.yaml
    python scripts/train.py --config configs/m1_char.yaml --set train.epochs=2
    python scripts/train.py --config configs/m2_char.yaml --fresh     # ignore last.pt

Stop with Ctrl+C at any time: last.pt is saved, and running the same command again
resumes from that step.  The progress bar shows the remaining time for the run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loguru import logger

from franco_to_arabic.training import setup_logging
from franco_to_arabic.training.config import load_config
from franco_to_arabic.training.evaluation import evaluate_checkpoint
from franco_to_arabic.training.trainer import Trainer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. train.epochs=2",
    )
    p.add_argument(
        "--fresh", action="store_true", help="start over even if last.pt exists"
    )
    p.add_argument(
        "--no-final-eval",
        action="store_true",
        help="skip scoring best.pt on the full dev_select split",
    )
    args = p.parse_args()

    config = load_config(args.config, args.set)
    run_dir = Path(config["output"]["runs"]) / config["name"]
    setup_logging(run_dir / "train.log")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    trainer = Trainer(config, fresh=args.fresh)
    summary = trainer.train()
    logger.info("training finished: {}", summary)
    del trainer

    if not args.no_final_eval:
        best = Path(config["output"]["checkpoints"]) / config["name"] / "best.pt"
        evaluate_checkpoint(
            best,
            config["data"]["dev"],
            run_dir,
            device=config["train"].get("device", "auto"),
        )


if __name__ == "__main__":
    main()
    # Everything is saved.  Skip the interpreter's teardown: on Windows, tearing down
    # DataLoader worker processes and CUDA at exit can crash with 0xC0000409 after
    # a successful run, which made run_queue report finished runs as failed.
    logger.complete()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
