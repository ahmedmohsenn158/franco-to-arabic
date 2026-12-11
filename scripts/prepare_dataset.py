"""Raw CSV -> data/interim/dataset_refined.parquet (the input of run_preprocessing.py).

Same rules as notebooks/01_eda_refined.ipynb (cells 4 and 6), without the EDA:
  * strip a UTF-8 BOM from the first column name;
  * cast ID to Int64; drop rows with a null/invalid ID or an empty Franco/Egyptian;
  * fail on duplicate IDs;
  * keep ID, Franco, Egyptian in the CSV order.

    uv run python scripts/prepare_dataset.py
    uv run python scripts/prepare_dataset.py --check   # compare with an existing file
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl


def load_refined(csv_path: Path) -> tuple[pl.DataFrame, int]:
    raw = pl.read_csv(csv_path, infer_schema_length=0, low_memory=True)
    first = raw.columns[0]
    if first != first.lstrip("﻿"):
        raw = raw.rename({first: first.lstrip("﻿")})
    missing = {"ID", "Franco", "Egyptian"} - set(raw.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}; found {raw.columns}")
    raw = raw.with_columns(pl.col("ID").cast(pl.Int64, strict=False))
    valid = raw.filter(pl.col("ID").is_not_null())
    if valid.height != valid["ID"].n_unique():
        raise ValueError("duplicate IDs in the raw dataset")
    refined = raw.filter(
        pl.col("ID").is_not_null()
        & pl.col("Franco").is_not_null()
        & pl.col("Egyptian").is_not_null()
        & (pl.col("Franco").str.strip_chars() != "")
        & (pl.col("Egyptian").str.strip_chars() != "")
    ).select(
        pl.col("ID").cast(pl.Int64),
        pl.col("Franco").cast(pl.String),
        pl.col("Egyptian").cast(pl.String),
    )
    return refined, raw.height


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--csv", type=Path, default=Path("data/raw/dataset.csv"))
    p.add_argument(
        "--out", type=Path, default=Path("data/interim/dataset_refined.parquet")
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="do not write; verify that --out already holds the same rows",
    )
    args = p.parse_args()
    t0 = time.time()
    refined, raw_rows = load_refined(args.csv)
    print(f"{raw_rows:,} raw rows -> {refined.height:,} kept ({time.time() - t0:.0f}s)")
    if args.check:
        existing = pl.read_parquet(args.out)
        same = existing.equals(refined)
        print(f"{args.out} identical: {same}")
        raise SystemExit(0 if same else 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    refined.write_parquet(args.out, compression="zstd")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
