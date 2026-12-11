"""Run preprocessing Modules 1-3 over the corpus.

Usage (from the repository root):
    .venv/bin/python scripts/run_preprocessing.py                 # all stages, full corpus
    .venv/bin/python scripts/run_preprocessing.py --sample 0.01   # 1% dry run into */sample/
    .venv/bin/python scripts/run_preprocessing.py --stages 2 3    # re-run later stages only
    .venv/bin/python scripts/run_preprocessing.py --log-level DEBUG

Stage 1 (Module 1 v2): data/interim/dataset_refined.parquet -> dataset_module1_v2.parquet
Stage 2 (Module 2):    -> data/interim/module2_{documents,lines}.parquet,
                          reports/preprocessing/module2/ (edit log, validation sheets)
Stage 3 (Module 3):    -> data/processed/{train,dev_select,dev_final}_segments.parquet,
                          {dev_select,dev_final}_documents.parquet, gap_map.json

Console logs show the current stage and step; the full DEBUG log is written to
logs/preprocessing.log.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from franco_to_arabic.corpus import STAGES, PipelinePaths, RunSettings, run_pipeline
from franco_to_arabic.corpus.settings import default_workers
from franco_to_arabic.log import configure_logging

DEFAULT_LOG_FILE = ROOT / "logs" / "preprocessing.log"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--stages", nargs="+", type=int, choices=sorted(STAGES), default=sorted(STAGES)
    )
    parser.add_argument(
        "--sample", type=float, default=None, help="stable ID-hash sample, e.g. 0.01"
    )
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--max-unit-chars", type=int, default=400)
    parser.add_argument(
        "--max-input-chars",
        type=int,
        default=512,
        help="longest model input; longer train segments are dropped",
    )
    parser.add_argument(
        "--duplicate-cap",
        type=int,
        default=20,
        help="most train segments per Franco text; 0 turns the cap off",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING"],
    )
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging(args.log_level, args.log_file)
    settings = RunSettings(
        sample_fraction=args.sample,
        workers=args.workers,
        batch_size=args.batch_size,
        max_unit_chars=args.max_unit_chars,
        max_input_chars=args.max_input_chars,
        duplicate_cap=args.duplicate_cap or None,
        log_level=args.log_level,
    )
    paths = PipelinePaths.for_run(ROOT, sample=settings.is_sample)
    run_pipeline(args.stages, paths, settings)


if __name__ == "__main__":
    main()
