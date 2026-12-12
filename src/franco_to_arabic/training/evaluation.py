"""Score a checkpoint on a document split, and write Kaggle predictions."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from loguru import logger

from ..features.char_word import CharWordFeaturizer
from ..models import EnsembleSeq2Seq
from ..segment import DEFAULT_MAX_UNIT_CHARS
from .checkpoint import load_for_inference
from .trainer import limit_gpu_memory, pick_device
from .translator import Translator, evaluate_documents

Checkpoints = str | Path | Sequence[str | Path]


def _as_list(checkpoint: Checkpoints) -> list[str | Path]:
    return [checkpoint] if isinstance(checkpoint, (str, Path)) else list(checkpoint)


def _load_system(checkpoint: Checkpoints, weights: Sequence[float] | None, device):
    """(model, source, target, gap_map, config) of one checkpoint or an ensemble."""
    paths = _as_list(checkpoint)
    if len(paths) == 1:
        if weights is not None:
            raise ValueError("weights need more than one checkpoint")
        return load_for_inference(paths[0], device)
    models, sources, targets, gap_maps, configs = zip(
        *(load_for_inference(path, device) for path in paths)
    )
    names = [c["name"] for c in configs]
    chars = [s.chars if isinstance(s, CharWordFeaturizer) else s for s in sources]
    for what, tokenizers in (("source", chars), ("target", targets)):
        vocabs = [getattr(t, "vocab", None) for t in tokenizers]
        if any(type(t) is not type(tokenizers[0]) for t in tokenizers) or any(
            v is None or v.tokens != vocabs[0].tokens for v in vocabs
        ):
            raise ValueError(
                f"{' + '.join(names)} can't be combined: their {what} vocabularies "
                "differ. Only models with the same units (e.g. characters) can vote "
                "on the same next token."
            )
    if any(g != gap_maps[0] for g in gap_maps):
        raise ValueError(f"{' + '.join(names)} were trained with different gap maps")
    # A char+word encoder yields the character ids plus the word ids, so its batches
    # also serve the character models.
    source = next((s for s in sources if isinstance(s, CharWordFeaturizer)), sources[0])
    config = {
        "name": "+".join(names),
        "representation": " + ".join(
            dict.fromkeys(c["representation"] for c in configs)
        ),
        "model": {"type": "ensemble"},
        "train": configs[0]["train"],
        "output": configs[0]["output"],
        "members": names,
        "checkpoints": [str(p) for p in paths],
        "weights": list(weights) if weights is not None else None,
    }
    model = EnsembleSeq2Seq(models, weights).to(device).eval()
    return model, source, targets[0], gap_maps[0], config


def _translator(
    checkpoint: Checkpoints,
    device: str,
    batch_chars: int,
    beam: int = 1,
    length_penalty: float = 1.0,
    max_unit_chars: int | None = None,
    weights: Sequence[float] | None = None,
):
    dev = pick_device(device)
    limit_gpu_memory(dev)
    model, source, target, gap_map, config = _load_system(checkpoint, weights, dev)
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
    checkpoint: Checkpoints,
    documents: str | Path,
    out_dir: str | Path | None = None,
    *,
    limit: int | None = None,
    device: str = "auto",
    batch_chars: int = 40_000,
    beam: int = 1,
    length_penalty: float = 1.0,
    max_unit_chars: int | None = None,
    weights: Sequence[float] | None = None,
) -> dict:
    """Whole-document CER/WER/exact match; writes predictions and metrics to out_dir
    (default: the run's folder).

    Several checkpoints are decoded together as an ensemble, with equal weights unless
    `weights` is given.

    `documents` is a *_documents.parquet split (Franco_clean / Egyptian_clean) or a
    test-style csv/parquet with ID, Franco, Egyptian.  A limit, beam > 1 or a unit
    length adds a suffix to the file names (dev_select_first1000_beam5_...), so the
    full greedy results, which run_queue checks for, are never overwritten.
    """
    translator, gap_map, config = _translator(
        checkpoint, device, batch_chars, beam, length_penalty, max_unit_chars, weights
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
    paths = _as_list(checkpoint)
    metrics["checkpoint"] = (
        str(paths[0]) if len(paths) == 1 else [str(p) for p in paths]
    )
    metrics["beam"] = beam
    metrics["length_penalty"] = length_penalty
    out = Path(out_dir or Path(config["output"]["runs"]) / config["name"])
    out.mkdir(parents=True, exist_ok=True)
    if len(paths) > 1:  # summarize_runs needs a config for every run folder
        metrics["weights"] = config["weights"]
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    stem = Path(documents).stem.replace("_documents", "")
    if limit:
        stem += f"_first{limit}"  # never overwrite the full-split results
    if beam > 1:
        stem += f"_beam{beam}"
    if max_unit_chars:
        stem += f"_units{max_unit_chars}"
    if weights is not None:
        stem += "_w" + "-".join(f"{w:g}" for w in weights)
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
    checkpoint: Checkpoints,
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
    weights: Sequence[float] | None = None,
) -> pl.DataFrame:
    """Kaggle submission: ID + predicted Egyptian for every row of the test file."""
    translator, gap_map, config = _translator(
        checkpoint, device, batch_chars, beam, length_penalty, max_unit_chars, weights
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
