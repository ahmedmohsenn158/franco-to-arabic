"""Score a checkpoint on a document split, and write Kaggle predictions."""

from __future__ import annotations

import json
import time
from pathlib import Path

import polars as pl
from loguru import logger

from ..segment import DEFAULT_MAX_UNIT_CHARS
from .checkpoint import load_for_inference
from .trainer import limit_gpu_memory, pick_device
from .translator import Translator, evaluate_documents


def _translator(
    checkpoint: str | Path,
    device: str,
    batch_chars: int,
    beam: int = 1,
    length_penalty: float = 1.0,
    max_unit_chars: int | None = None,
):
    dev = pick_device(device)
    limit_gpu_memory(dev)
    model, source, target, gap_map, config = load_for_inference(checkpoint, dev)
    amp = config["train"].get("amp", "bf16") if dev.type == "cuda" else None
    translator = Translator(
        model,
        source,
        target,
        dev,
        amp=amp,
        batch_chars=batch_chars,
        beam=beam,
        length_penalty=length_penalty,
        max_unit_chars=max_unit_chars or DEFAULT_MAX_UNIT_CHARS,
    )
    return translator, gap_map, config


def read_table(path: str | Path) -> pl.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, infer_schema_length=0)  # every column as text


def evaluate_checkpoint(
    checkpoint: str | Path,
    documents: str | Path,
    out_dir: str | Path,
    *,
    limit: int | None = None,
    device: str = "auto",
    batch_chars: int = 40_000,
    beam: int = 1,
    length_penalty: float = 1.0,
    max_unit_chars: int | None = None,
) -> dict:
    """Whole-document CER/WER/exact match; writes predictions and metrics to out_dir.

    `documents` is a *_documents.parquet split (Franco_clean / Egyptian_clean) or a
    test-style csv/parquet with ID, Franco, Egyptian.  A limit, beam > 1 or a unit
    length adds a suffix to the file names (dev_select_first1000_beam5_...), so the
    full greedy results, which run_queue checks for, are never overwritten.
    """
    translator, gap_map, config = _translator(
        checkpoint, device, batch_chars, beam, length_penalty, max_unit_chars
    )
    frame = read_table(documents)
    if "Franco_clean" in frame.columns:
        frame = frame.rename({"Franco_clean": "Franco", "Egyptian_clean": "Egyptian"})
    if limit:
        frame = frame.head(limit)
    start = time.time()
    metrics, predictions = evaluate_documents(
        translator,
        frame["Franco"].to_list(),
        frame["Egyptian"].to_list(),
        gap_map,
        progress=True,
        desc=f"{config['name']} on {Path(documents).stem}",
    )
    metrics["seconds"] = round(time.time() - start, 1)
    metrics["checkpoint"] = str(checkpoint)
    metrics["beam"] = beam
    metrics["length_penalty"] = length_penalty
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(documents).stem.replace("_documents", "")
    if limit:
        stem += f"_first{limit}"  # never overwrite the full-split results
    if beam > 1:
        stem += f"_beam{beam}"
    if max_unit_chars:
        stem += f"_units{max_unit_chars}"
    metrics["max_unit_chars"] = max_unit_chars or DEFAULT_MAX_UNIT_CHARS
    frame.select("ID", "Egyptian").with_columns(
        pl.Series("prediction", predictions)
    ).write_parquet(out / f"{stem}_predictions.parquet")
    (out / f"{stem}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    logger.info(
        "{} on {}: CER {:.4f}, WER {:.4f}, exact {:.3f}",
        config["name"],
        stem,
        metrics["cer"],
        metrics["wer"],
        metrics["exact_match"],
    )
    return metrics


def predict_file(
    checkpoint: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    *,
    device: str = "auto",
    batch_chars: int = 40_000,
    id_column: str = "ID",
    source_column: str = "Franco",
    target_column: str = "Egyptian",
    beam: int = 1,
    length_penalty: float = 1.0,
    max_unit_chars: int | None = None,
) -> pl.DataFrame:
    """Kaggle submission: ID + predicted Egyptian for every row of the test file."""
    translator, gap_map, config = _translator(
        checkpoint, device, batch_chars, beam, length_penalty, max_unit_chars
    )
    frame = read_table(input_path)
    sources = frame[source_column].fill_null("").to_list()
    predictions = translator.translate_documents(
        sources, gap_map, progress=True, desc=f"{config['name']} predicting"
    )
    submission = pl.DataFrame({id_column: frame[id_column], target_column: predictions})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        submission.write_parquet(output_path)
    else:  # fields with newlines/quotes are quoted, so multi-line documents survive
        submission.write_csv(output_path)
    logger.info("wrote {:,} predictions to {}", submission.height, output_path)
    return submission
