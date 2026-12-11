"""Stage 3 - Module 3: segments, cluster audit, split, QA and reassembly rule."""

from __future__ import annotations

import collections
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from ...clean import DocumentStatus, LineStatus
from ...clusters import CLUSTER_FLAGS, cluster_flags
from ...log import display_path, log_duration
from ...metrics import evaluate
from ...normalize import (
    REPLACEMENT_CHARACTER,
    NormalizationConfig,
    wrong_symbol_patterns,
)
from ...script_detection import (
    ARABIC_BLOCK_RE,
    LATIN_LETTER_RE,
    OTHER_SCRIPT_RE,
    PICTOGRAPH_RE,
    WESTERN_DIGIT_RE,
)
from ...segment import (
    SegmentLevel,
    join_layout,
    map_gaps,
    merge_gaps_after_drop,
    segment_line_pair,
)
from ...split import DEV_SPLIT_NAMES, SPLIT_NAMES, assign_splits
from ..reporting import markdown_table, write_audit
from ..settings import PipelinePaths
from ..streaming import ParquetStreamWriter
from .base import Stage, StageContext, require

# Length-ratio filter: bounds are these quantiles of the train ratio
# distribution, fitted separately for segments shorter than SHORT_SEGMENT_CHARS.
RATIO_QUANTILES = (0.005, 0.995)
SHORT_SEGMENT_CHARS = 20
VERY_SHORT_SEGMENT_CHARS = 10
CLUSTER_DROP_MAX_SHARE = 0.01
# Blank-line gaps are capped at MAX_GAP; a gap seen fewer than MIN_GAP_SUPPORT
# times in train keeps the source gap.
MAX_GAP = 5
MIN_GAP_SUPPORT = 100
GAP_RULE = "learned_map"

LINE_COLUMNS = ["ID", "line_idx", "src_gap", "tgt_gap", "status", "Franco", "Egyptian"]
LINE_BATCH_SIZE = 50_000
QA_BATCH_SIZE = 100_000

SEGMENT_SCHEMA = pa.schema(
    [
        ("ID", pa.int64()),
        ("line_idx", pa.int32()),
        ("seg_idx", pa.int32()),
        ("level", pa.string()),
        ("split", pa.string()),
        ("Franco", pa.string()),
        ("Egyptian", pa.string()),
        ("src_len", pa.int32()),
        ("tgt_len", pa.int32()),
        ("ratio", pa.float32()),
        *[(flag, pa.bool_()) for flag in CLUSTER_FLAGS],
    ]
)

# (line_idx, src_gap, kept, Egyptian text) of one dev document line.
DevLine = tuple[int, int, bool, str]


# ---------------------------------------------------------------------------
# 1. Document split
# ---------------------------------------------------------------------------


def assign_document_splits(documents: pl.DataFrame, seed: int) -> dict[int, str]:
    """Split of every non-excluded document; a group never spans two splits."""
    eligible = documents.filter(pl.col("status") != DocumentStatus.EXCLUDED.value)
    keys = eligible["group_key"].to_list()
    assignment = assign_splits(keys, seed=seed)
    split_of = dict(
        zip(eligible["ID"].to_list(), [assignment[k] for k in keys], strict=True)
    )
    leaked_groups = (
        eligible.with_columns(pl.col("ID").replace_strict(split_of).alias("split"))
        .group_by("group_key")
        .agg(pl.col("split").n_unique())
        .filter(pl.col("split") > 1)
        .height
    )
    require(leaked_groups == 0, f"{leaked_groups} document groups span two splits")
    return split_of


# ---------------------------------------------------------------------------
# 2. Segments
# ---------------------------------------------------------------------------


@dataclass
class SegmentCollection:
    """By-products of the segment pass needed by the later steps."""

    dev_lines: dict[int, list[DevLine]] = field(
        default_factory=lambda: collections.defaultdict(list)
    )
    gap_counts: dict[int, collections.Counter] = field(
        default_factory=lambda: collections.defaultdict(collections.Counter)
    )
    levels: collections.Counter = field(default_factory=collections.Counter)


def _segment_rows(
    doc_id: int,
    line_idx: int,
    split: str,
    franco: str,
    egyptian: str,
    max_unit_chars: int,
) -> list[dict[str, Any]]:
    rows = []
    for seg_idx, (source, target, level) in enumerate(
        segment_line_pair(franco, egyptian, max_unit_chars)
    ):
        rows.append(
            {
                "ID": doc_id,
                "line_idx": line_idx,
                "seg_idx": seg_idx,
                "level": level,
                "split": split,
                "Franco": source,
                "Egyptian": target,
                "src_len": len(source),
                "tgt_len": len(target),
                "ratio": len(target) / max(1, len(source)),
                **cluster_flags(source, target),
            }
        )
    return rows


def build_segments(
    paths: PipelinePaths,
    split_of: dict[int, str],
    documents_with_drops: set[int],
    max_unit_chars: int,
    output: Path,
) -> SegmentCollection:
    """Stream kept line pairs into segments; collect dev lines and gap counts."""
    collection = SegmentCollection()
    with ParquetStreamWriter(output, SEGMENT_SCHEMA) as writer:
        lines = pq.ParquetFile(paths.module2_lines)
        for record_batch in lines.iter_batches(
            batch_size=LINE_BATCH_SIZE, columns=LINE_COLUMNS
        ):
            rows = []
            batch = record_batch.to_pydict()
            for doc_id, line_idx, src_gap, tgt_gap, status, franco, egyptian in zip(
                *(batch[column] for column in LINE_COLUMNS), strict=True
            ):
                split = split_of.get(doc_id)
                if split is None:
                    continue
                kept = status != LineStatus.DROPPED
                if split != "train":
                    collection.dev_lines[doc_id].append(
                        (line_idx, src_gap, kept, egyptian)
                    )
                if not kept:
                    continue
                if (
                    split == "train"
                    and line_idx > 0
                    and doc_id not in documents_with_drops
                ):
                    collection.gap_counts[min(src_gap, MAX_GAP)][
                        min(tgt_gap, MAX_GAP)
                    ] += 1
                segment_rows = _segment_rows(
                    doc_id, line_idx, split, franco, egyptian, max_unit_chars
                )
                collection.levels.update(row["level"] for row in segment_rows)
                rows.extend(segment_rows)
            writer.write(rows)
            logger.debug("segmented {:,} line rows", record_batch.num_rows)
    return collection


# ---------------------------------------------------------------------------
# 3-5. Ratio filter, cluster audit, split files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RatioBounds:
    """Accepted target/source length ratios (long and short segments)."""

    long: tuple[float, float]
    short: tuple[float, float]

    @classmethod
    def fit(cls, train_segments: pl.LazyFrame) -> RatioBounds:
        low, high = RATIO_QUANTILES
        quantiles = (
            train_segments.with_columns(
                (pl.col("src_len") < SHORT_SEGMENT_CHARS).alias("short")
            )
            .group_by("short")
            .agg(
                pl.col("ratio").quantile(low).alias("lo"),
                pl.col("ratio").quantile(high).alias("hi"),
            )
            .collect()
        )
        by_kind = {
            row["short"]: (row["lo"], row["hi"])
            for row in quantiles.iter_rows(named=True)
        }
        long = by_kind[False]
        return cls(long=long, short=by_kind.get(True, long))

    def __str__(self) -> str:
        (lo_long, hi_long), (lo_short, hi_short) = self.long, self.short
        return (
            f"long [{lo_long:.3f}, {hi_long:.3f}], "
            f"under {SHORT_SEGMENT_CHARS} chars [{lo_short:.3f}, {hi_short:.3f}]"
        )

    def accepts(self) -> pl.Expr:
        return (
            pl.when(pl.col("src_len") < SHORT_SEGMENT_CHARS)
            .then(pl.col("ratio").is_between(*self.short))
            .otherwise(pl.col("ratio").is_between(*self.long))
        )


@dataclass(frozen=True)
class ClusterAudit:
    """Cluster sizes on train (before filtering) and the clusters dropped."""

    counts: dict[str, int]
    dropped_from_train: list[str]

    @classmethod
    def measure(cls, train_segments: pl.LazyFrame, bounds: RatioBounds) -> ClusterAudit:
        counts = (
            train_segments.select(
                pl.len().alias("segments"),
                *[pl.col(flag).sum() for flag in CLUSTER_FLAGS],
                (pl.col("src_len") < VERY_SHORT_SEGMENT_CHARS)
                .sum()
                .alias("very_short"),
                (~bounds.accepts()).sum().alias("ratio_outlier"),
                (pl.col("level") == SegmentLevel.LONG_LINE.value)
                .sum()
                .alias("long_line"),
                (pl.col("level") == SegmentLevel.SENTENCE.value)
                .sum()
                .alias("sentence_split"),
            )
            .collect()
            .row(0, named=True)
        )
        total = max(1, counts["segments"])
        dropped = [
            f for f in CLUSTER_FLAGS if counts[f] / total < CLUSTER_DROP_MAX_SHARE
        ]
        return cls(counts=counts, dropped_from_train=dropped)

    def train_filter(self) -> pl.Expr:
        keep = pl.lit(True)
        for flag in self.dropped_from_train:
            keep = keep & ~pl.col(flag)
        return keep

    def decision(self, cluster: str) -> str:
        if cluster in self.dropped_from_train:
            return "dropped from train"
        return "filtered (ratio)" if cluster == "ratio_outlier" else "kept"


@dataclass(frozen=True)
class TrainSelection:
    """Train-only removals made after the ratio and cluster filters."""

    max_input_chars: int
    duplicate_cap: int | None
    too_long: int = 0
    duplicate_sources: int = 0
    duplicates_removed: int = 0

    def to_payload(self) -> dict[str, int | None]:
        return {
            "max_input_chars": self.max_input_chars,
            "too_long": self.too_long,
            "duplicate_cap": self.duplicate_cap,
            "duplicate_sources": self.duplicate_sources,
            "duplicates_removed": self.duplicates_removed,
        }


def proportional_quotas(counts: dict[str, int], cap: int) -> dict[str, int]:
    """Share ``cap`` copies among targets in proportion to their counts.

    Largest-remainder rounding: the quotas add up to exactly ``cap``, so the
    most frequent target stays the most frequent. Under the cap nothing changes.
    """
    total = sum(counts.values())
    if total <= cap:
        return dict(counts)
    exact = {target: n * cap / total for target, n in counts.items()}
    quotas = {target: int(share) for target, share in exact.items()}
    leftover = cap - sum(quotas.values())
    by_remainder = sorted(
        counts, key=lambda target: (quotas[target] - exact[target], -counts[target])
    )
    for target in by_remainder[:leftover]:
        quotas[target] += 1
    return quotas


def cap_duplicates(
    segments: pl.LazyFrame, cap: int | None
) -> tuple[pl.LazyFrame, int, int]:
    """Keep at most ``cap`` segments per Franco text, targets in proportion.

    Returns the capped frame, the number of Franco texts over the cap and the
    number of segments removed. The copies kept are the earliest by ID.
    """
    if cap is None:
        return segments, 0, 0
    heavy = (
        segments.group_by("Franco")
        .len()
        .filter(pl.col("len") > cap)
        .collect()["Franco"]
        .to_list()
    )
    if not heavy:
        return segments, 0, 0
    heavy_rows = (
        segments.filter(pl.col("Franco").is_in(heavy))
        .collect()
        .sort("ID", "line_idx", "seg_idx")
    )
    pair_counts: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for franco, egyptian, n in heavy_rows.group_by("Franco", "Egyptian").len().rows():
        pair_counts[franco][egyptian] = n
    quotas = pl.DataFrame(
        [
            (franco, egyptian, quota)
            for franco, targets in pair_counts.items()
            for egyptian, quota in proportional_quotas(targets, cap).items()
        ],
        schema={"Franco": pl.String, "Egyptian": pl.String, "_quota": pl.Int64},
        orient="row",
    )
    kept = (
        heavy_rows.with_columns(
            pl.int_range(pl.len()).over("Franco", "Egyptian").alias("_rank")
        )
        .join(quotas, on=["Franco", "Egyptian"], how="left", maintain_order="left")
        .filter(pl.col("_rank") < pl.col("_quota"))
        .drop("_rank", "_quota")
    )
    rest = segments.filter(~pl.col("Franco").is_in(heavy))
    removed = heavy_rows.height - kept.height
    return pl.concat([rest, kept.lazy()]), len(heavy), removed


def select_train_segments(
    candidates: pl.LazyFrame, max_input_chars: int, duplicate_cap: int | None
) -> tuple[pl.LazyFrame, TrainSelection]:
    """Drop train segments longer than the model input, then cap duplicates."""
    too_long = candidates.filter(pl.col("src_len") > max_input_chars)
    n_too_long = too_long.select(pl.len()).collect().item()
    fitting = candidates.filter(pl.col("src_len") <= max_input_chars)
    capped, sources, removed = cap_duplicates(fitting, duplicate_cap)
    return capped, TrainSelection(
        max_input_chars=max_input_chars,
        duplicate_cap=duplicate_cap,
        too_long=n_too_long,
        duplicate_sources=sources,
        duplicates_removed=removed,
    )


def write_split_segments(
    segments: pl.LazyFrame,
    paths: PipelinePaths,
    bounds: RatioBounds,
    audit: ClusterAudit,
    max_input_chars: int,
    duplicate_cap: int | None,
) -> tuple[dict[str, dict[str, int]], TrainSelection]:
    """Ratio filter on every split; cluster, length and duplicate filters on train only."""
    counts = {}
    selection = TrainSelection(max_input_chars, duplicate_cap)
    for split in SPLIT_NAMES:
        keep = (pl.col("split") == split) & bounds.accepts()
        selected = segments.filter(keep)
        if split == "train":
            selected, selection = select_train_segments(
                selected.filter(audit.train_filter()), max_input_chars, duplicate_cap
            )
            logger.info(
                "train: dropped {:,} segments over {} chars; capped {:,} Franco texts "
                "at {} copies ({:,} segments removed)",
                selection.too_long,
                max_input_chars,
                selection.duplicate_sources,
                duplicate_cap,
                selection.duplicates_removed,
            )
        target = paths.segments(split)
        selected.sink_parquet(target, compression="zstd")
        n, src_chars, tgt_chars = (
            pl.scan_parquet(target)
            .select(pl.len(), pl.col("src_len").sum(), pl.col("tgt_len").sum())
            .collect()
            .row(0)
        )
        counts[split] = {"segments": n, "src_chars": src_chars, "tgt_chars": tgt_chars}
        logger.info("{}: {:,} segments -> {}", split, n, display_path(target))
    return counts, selection


# ---------------------------------------------------------------------------
# 6. QA
# ---------------------------------------------------------------------------


_STRAY_CHARACTER_RE = re.compile(f"[{REPLACEMENT_CHARACTER}\u0300-\u036f]")
_BAD_SPACING_RE = re.compile(r"  |^ | $", re.MULTILINE)


@dataclass(frozen=True)
class TextChecks:
    """Characters a kept (Franco, Egyptian) pair must never contain."""

    wrong_source_symbol: re.Pattern[str] | None
    wrong_target_symbol: re.Pattern[str] | None

    @classmethod
    def for_config(cls, normalization: NormalizationConfig) -> TextChecks:
        return cls(*wrong_symbol_patterns(normalization))

    def violations(self, source: str, target: str) -> list[str]:
        both = (source, target)
        found = {
            # Any Arabic-block character: letters, diacritics, ، ؛ ؟, ٠-٩, tatweel.
            "arabic_in_source": ARABIC_BLOCK_RE.search(source) is not None,
            "latin_or_digit_in_target": bool(
                LATIN_LETTER_RE.search(target) or WESTERN_DIGIT_RE.search(target)
            ),
            "empty_side": not source.strip() or not target.strip(),
            "wrong_symbols": bool(
                (self.wrong_source_symbol and self.wrong_source_symbol.search(source))
                or (
                    self.wrong_target_symbol and self.wrong_target_symbol.search(target)
                )
            ),
            "other_script": any(OTHER_SCRIPT_RE.search(text) for text in both),
            "pictograph": any(PICTOGRAPH_RE.search(text) for text in both),
            "stray_character": any(_STRAY_CHARACTER_RE.search(text) for text in both),
            "bad_spacing": any(_BAD_SPACING_RE.search(text) for text in both),
        }
        return [name for name, hit in found.items() if hit]


def check_segment_quality(
    paths: PipelinePaths, normalization: NormalizationConfig
) -> dict[str, dict[str, list[str]]]:
    """Check every segment for unwanted characters; report dev characters unseen in train."""
    checks = TextChecks.for_config(normalization)
    seen: dict[str, tuple[set[str], set[str]]] = {}
    for split in SPLIT_NAMES:
        violations: collections.Counter = collections.Counter()
        source_chars: set[str] = set()
        target_chars: set[str] = set()
        parquet = pq.ParquetFile(paths.segments(split))
        for record_batch in parquet.iter_batches(
            batch_size=QA_BATCH_SIZE, columns=["Franco", "Egyptian"]
        ):
            batch = record_batch.to_pydict()
            for source, target in zip(batch["Franco"], batch["Egyptian"], strict=True):
                violations.update(checks.violations(source, target))
                source_chars.update(source)
                target_chars.update(target)
        require(
            not any(violations.values()), f"QA failed for {split}: {dict(violations)}"
        )
        seen[split] = (source_chars, target_chars)
        logger.debug("QA passed for {}", split)
    train_source, train_target = seen["train"]
    return {
        split: {
            "unseen_source_chars": sorted(seen[split][0] - train_source),
            "unseen_target_chars": sorted(seen[split][1] - train_target),
        }
        for split in DEV_SPLIT_NAMES
    }


def check_document_quality(
    paths: PipelinePaths, split_of: dict[int, str], checks: TextChecks
) -> dict[str, int]:
    """Check every kept document (all splits, aligned or not) for unwanted characters."""
    checked: collections.Counter = collections.Counter()
    violations: collections.Counter = collections.Counter()
    examples: dict[str, int] = {}
    parquet = pq.ParquetFile(paths.module2_documents)
    for record_batch in parquet.iter_batches(
        batch_size=QA_BATCH_SIZE // 10, columns=["ID", "Franco_clean", "Egyptian_clean"]
    ):
        batch = record_batch.to_pydict()
        for doc_id, source, target in zip(
            batch["ID"], batch["Franco_clean"], batch["Egyptian_clean"], strict=True
        ):
            split = split_of.get(doc_id)
            if split is None:
                continue
            checked[split] += 1
            for name in checks.violations(source, target):
                violations[name] += 1
                examples.setdefault(name, doc_id)
    require(
        not violations,
        f"document QA failed: {dict(violations)}; example IDs {examples}",
    )
    return dict(checked)


# ---------------------------------------------------------------------------
# 7. Dev documents and the blank-line gap map
# ---------------------------------------------------------------------------


def write_dev_documents(
    paths: PipelinePaths, split_of: dict[int, str]
) -> dict[int, str | None]:
    """Write the cleaned dev documents; return their Egyptian text by ID."""
    dev_ids = [doc_id for doc_id, split in split_of.items() if split != "train"]
    documents = pl.read_parquet(
        paths.module2_documents,
        columns=["ID", "status", "n_dropped", "Franco_clean", "Egyptian_clean"],
    ).filter(pl.col("ID").is_in(dev_ids))
    for split in DEV_SPLIT_NAMES:
        ids = [doc_id for doc_id in dev_ids if split_of[doc_id] == split]
        subset = documents.filter(pl.col("ID").is_in(ids)).sort("ID")
        subset.write_parquet(paths.documents(split), compression="zstd")
        logger.info(
            "{}: {:,} documents -> {}",
            split,
            subset.height,
            display_path(paths.documents(split)),
        )
    return dict(
        zip(
            documents["ID"].to_list(),
            documents["Egyptian_clean"].to_list(),
            strict=True,
        )
    )


def fit_gap_map(gap_counts: dict[int, collections.Counter]) -> dict[int, int]:
    """Most frequent target gap per source gap; under-supported gaps keep the source gap."""
    return {
        gap: counts.most_common(1)[0][0]
        if sum(counts.values()) >= MIN_GAP_SUPPORT
        else gap
        for gap, counts in sorted(gap_counts.items())
    }


def oracle_formatting_scores(
    dev_lines: dict[int, list[DevLine]],
    split_of: dict[int, str],
    references: dict[int, str | None],
    candidate_maps: dict[str, dict[int, int] | None],
) -> dict[str, dict[str, float]]:
    """Re-join gold dev_final target lines with each gap rule and score them.

    This is the best CER a perfect line-level model could reach with each rule.
    """
    gold: list[str] = []
    rejoined: dict[str, list[str]] = {name: [] for name in candidate_maps}
    for doc_id, items in dev_lines.items():
        reference = references.get(doc_id)
        if split_of[doc_id] != "dev_final" or reference is None:
            continue
        items.sort()
        keep = [kept for _, _, kept, _ in items]
        if not any(keep):
            continue
        gaps = merge_gaps_after_drop([gap for _, gap, _, _ in items], keep)
        lines = [text for _, _, kept, text in items if kept]
        gold.append(reference)
        for name, gap_map in candidate_maps.items():
            predicted = (
                map_gaps([min(g, MAX_GAP) for g in gaps], gap_map) if gap_map else gaps
            )
            rejoined[name].append(join_layout(lines, predicted))
    return {name: evaluate(predictions, gold) for name, predictions in rejoined.items()}


def write_gap_map(
    paths: PipelinePaths, gap_map: dict[int, int], oracle: dict[str, dict[str, float]]
) -> None:
    identity = {gap: gap for gap in range(MAX_GAP + 1)}
    payload = {
        "rule": GAP_RULE,
        "gap_map": gap_map or identity,
        "oracle_formatting_cer": oracle,
    }
    paths.gap_map.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("gap map written: {} {}", display_path(paths.gap_map), gap_map)


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------


@dataclass
class SegmentationResult:
    """Everything the Module 3 audit reports."""

    split_documents: dict[str, int]
    levels: dict[str, int]
    bounds: RatioBounds
    audit: ClusterAudit
    selection: TrainSelection
    segment_counts: dict[str, dict[str, int]]
    unseen_characters: dict[str, dict[str, list[str]]]
    gap_counts: dict[int, dict[int, int]]
    gap_map: dict[int, int]
    oracle: dict[str, dict[str, float]]

    def to_payload(self) -> dict[str, Any]:
        return {
            "split_documents": self.split_documents,
            "segment_levels": self.levels,
            "ratio_bounds": {
                "long": list(self.bounds.long),
                "short": list(self.bounds.short),
            },
            "cluster_audit_train": self.audit.counts,
            "clusters_dropped_from_train": self.audit.dropped_from_train,
            "train_selection": self.selection.to_payload(),
            "segments": self.segment_counts,
            "qa_unseen_characters": self.unseen_characters,
            "oracle_formatting": self.oracle,
            "gap_rule": GAP_RULE,
        }

    def to_markdown(self, seed: int) -> str:
        total = max(1, self.audit.counts["segments"])
        cluster_rows = [
            (name, count, f"{count / total:.2%}", self.audit.decision(name))
            for name, count in self.audit.counts.items()
            if name != "segments"
        ]
        segment_rows = [
            (split, c["segments"], c["src_chars"], c["tgt_chars"])
            for split, c in self.segment_counts.items()
        ]
        oracle_rows = [
            (name, f"{s['cer']:.5f}", f"{s['exact_match']:.3f}")
            for name, s in self.oracle.items()
        ]
        selection = self.selection
        levels = ", ".join(f"{name}: {count:,}" for name, count in self.levels.items())
        (lo_long, hi_long), (lo_short, hi_short) = self.bounds.long, self.bounds.short
        flags = "`, `".join(CLUSTER_FLAGS)
        return f"""
# Module 3 - Segmentation, cluster audit, QA and split

## Split (document level, grouped by normalized Franco; seed {seed})
{markdown_table(sorted(self.split_documents.items()), ("Split", "Documents"))}

No document group spans two splits (checked).

## Segments after filtering (length ratio on all splits; rare clusters, length and duplicates on train only)
{markdown_table(segment_rows, ("Split", "Segments", "Source chars", "Target chars"))}

Levels before filtering: {levels}. Ratio bounds (target/source length, 0.5-99.5th percentile of train):
long segments [{lo_long:.3f}, {hi_long:.3f}], segments under {SHORT_SEGMENT_CHARS} chars [{lo_short:.3f}, {hi_short:.3f}].

## Cluster audit on train segments before filtering 
{markdown_table(cluster_rows, ("Cluster", "Segments", "Share", "Decision"))}

Flagged clusters (`{flags}`) rarer than {CLUSTER_DROP_MAX_SHARE:.0%} of train segments are
inconsistent with the dominant convention (digits copied as digits, list markers kept, separator spacing copied),
so they are dropped from train. Dev sets keep them because they mirror the test distribution.

## Train-only length limit and duplicate cap (after the filters above)
- Segments over {selection.max_input_chars} source characters (the model input limit) dropped: {selection.too_long:,}.
  At test time a longer unit is cut at a space instead.
- Duplicate cap: at most {selection.duplicate_cap} segments per Franco text, targets kept in proportion.
  {selection.duplicate_sources:,} Franco texts were over the cap; {selection.duplicates_removed:,} segments removed.

## Document reassembly: oracle formatting CER on dev_final
Gold target lines re-joined with each blank-line rule (the floor a perfect line-level model reaches).
The rule used is the per-gap majority map fitted on train, `{self.gap_map}`; dev_final only reports it:
{markdown_table(oracle_rows, ("Rule", "CER", "Exact match"))}

Rule used: **{GAP_RULE}** (saved to `gap_map.json`). Train (source gap -> target gap) counts: {self.gap_counts}.

## QA
Every segment and every kept document (all splits, aligned or not) passed the character checks:
no Arabic-block character in sources; no Latin letter or Western digit in targets; no other script,
pictograph, U+FFFD or stray accent; the right symbols on each side; no double or line-edge spaces;
no empty side. Characters unseen in train:
{json.dumps(self.unseen_characters, ensure_ascii=False)}
"""


class SegmentationStage(Stage):
    number = 3
    title = "Module 3 - segmentation, cluster audit, split"

    def run(self, context: StageContext) -> None:
        paths, settings = context.paths, context.settings
        documents = pl.read_parquet(
            paths.module2_documents, columns=["ID", "group_key", "status", "n_dropped"]
        )
        with log_duration("assigning document splits"):
            split_of = assign_document_splits(documents, settings.seed)
        documents_with_drops = set(
            documents.filter(pl.col("n_dropped") > 0)["ID"].to_list()
        )

        all_segments_path = paths.processed / "_segments_all.parquet"
        with log_duration("building segments from kept line pairs"):
            collection = build_segments(
                paths,
                split_of,
                documents_with_drops,
                settings.max_unit_chars,
                all_segments_path,
            )
        all_segments = pl.scan_parquet(all_segments_path)
        train_segments = all_segments.filter(pl.col("split") == "train")

        with log_duration("fitting length-ratio bounds and auditing clusters"):
            bounds = RatioBounds.fit(train_segments)
            audit = ClusterAudit.measure(train_segments, bounds)
        logger.info(
            "ratio bounds {}; clusters dropped from train: {}",
            bounds,
            audit.dropped_from_train,
        )

        with log_duration("writing split segment files"):
            segment_counts, selection = write_split_segments(
                all_segments,
                paths,
                bounds,
                audit,
                settings.max_input_chars,
                settings.duplicate_cap,
            )
        all_segments_path.unlink()

        with log_duration("QA checks"):
            unseen = check_segment_quality(paths, settings.normalization)
            checked = check_document_quality(
                paths, split_of, TextChecks.for_config(settings.normalization)
            )
        logger.info("document QA passed: {}", checked)
        with log_duration("writing dev documents and fitting the gap map"):
            references = write_dev_documents(paths, split_of)
            gap_map = fit_gap_map(collection.gap_counts)
            candidate_maps = {
                "copy_source_gaps": None,
                GAP_RULE: gap_map,
                "no_blank_lines": dict.fromkeys(range(MAX_GAP + 1), 0),
            }
            oracle = oracle_formatting_scores(
                collection.dev_lines, split_of, references, candidate_maps
            )
            write_gap_map(paths, gap_map, oracle)

        result = SegmentationResult(
            split_documents=dict(collections.Counter(split_of.values())),
            levels={str(level): n for level, n in collection.levels.items()},
            bounds=bounds,
            audit=audit,
            selection=selection,
            segment_counts=segment_counts,
            unseen_characters=unseen,
            gap_counts={g: dict(c) for g, c in sorted(collection.gap_counts.items())},
            gap_map=gap_map,
            oracle=oracle,
        )
        write_audit(
            paths.module3_reports,
            "module3_audit",
            result.to_payload(),
            result.to_markdown(settings.seed),
        )
        logger.success(
            "segments: {}",
            ", ".join(
                f"{split}={c['segments']:,}" for split, c in segment_counts.items()
            ),
        )
