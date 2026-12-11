"""Stage 1 - Module 1 v2: deterministic normalization of the whole corpus."""

from __future__ import annotations

import collections
from functools import partial

import emoji
import pyarrow as pa
from loguru import logger

from ...log import display_path
from ...normalize import NormalizationConfig, transform_egyptian, transform_franco
from ...script_detection import WESTERN_DIGIT_RE
from ..reporting import ProgressLogger, markdown_table, write_audit
from ..streaming import Batch, ParquetStreamWriter, iter_batches
from .base import Stage, StageContext, require

MODULE1_SCHEMA = pa.schema(
    [
        ("ID", pa.int64()),
        ("Franco_original", pa.string()),
        ("Egyptian_original", pa.string()),
        ("Franco", pa.string()),
        ("Egyptian", pa.string()),
    ]
)
INPUT_COLUMNS = ["ID", "Franco", "Egyptian"]
# Documents whose ID is divisible by this are re-checked for residual emoji (~1%).
SPOT_CHECK_MODULUS = 97


def count_emoji_sequences(text: str) -> int:
    return sum(
        1 for match in emoji.emoji_list(text) if match["emoji"] in emoji.EMOJI_DATA
    )


def normalize_batch(
    batch: Batch, config: NormalizationConfig
) -> tuple[list[dict], collections.Counter]:
    """Worker: normalize one batch and collect its audit statistics."""
    rows = []
    stats: collections.Counter = collections.Counter()
    for doc_id, franco, egyptian in zip(
        batch["ID"], batch["Franco"], batch["Egyptian"], strict=True
    ):
        new_franco = transform_franco(franco, config)
        new_egyptian = transform_egyptian(egyptian, config)
        rows.append(
            {
                "ID": doc_id,
                "Franco_original": franco,
                "Egyptian_original": egyptian,
                "Franco": new_franco,
                "Egyptian": new_egyptian,
            }
        )
        _accumulate_document_stats(
            stats, doc_id, franco, egyptian, new_franco, new_egyptian
        )
    return rows, stats


def _accumulate_document_stats(
    stats: collections.Counter,
    doc_id: int,
    franco: str,
    egyptian: str,
    new_franco: str,
    new_egyptian: str,
) -> None:
    franco_emoji = count_emoji_sequences(franco)
    egyptian_emoji = count_emoji_sequences(egyptian)
    stats["documents"] += 1
    stats["franco_changed"] += new_franco != franco
    stats["egyptian_changed"] += new_egyptian != egyptian
    stats["franco_emoji_sequences"] += franco_emoji
    stats["egyptian_emoji_sequences"] += egyptian_emoji
    stats["franco_emoji_documents"] += franco_emoji > 0
    stats["egyptian_emoji_documents"] += egyptian_emoji > 0
    stats["franco_chars_before"] += len(franco)
    stats["franco_chars_after"] += len(new_franco)
    stats["egyptian_chars_before"] += len(egyptian)
    stats["egyptian_chars_after"] += len(new_egyptian)
    stats["egyptian_western_digit_documents_after"] += bool(
        WESTERN_DIGIT_RE.search(new_egyptian)
    )
    stats["egyptian_double_space_documents_after"] += "  " in new_egyptian
    stats["empty_after"] += not new_franco.strip() or not new_egyptian.strip()
    if doc_id % SPOT_CHECK_MODULUS == 0:
        stats["spot_checked"] += 1
        stats["spot_residual_emoji"] += count_emoji_sequences(
            new_franco
        ) + count_emoji_sequences(new_egyptian)


class NormalizationStage(Stage):
    number = 1
    title = "Module 1 v2 - normalization"

    def run(self, context: StageContext) -> None:
        paths, settings = context.paths, context.settings
        logger.info(
            "normalizing {} -> {}",
            display_path(paths.refined_dataset),
            display_path(paths.module1_dataset),
        )
        batches = iter_batches(
            paths.refined_dataset,
            INPUT_COLUMNS,
            settings.batch_size,
            settings.sample_fraction,
        )
        worker = partial(normalize_batch, config=settings.normalization)
        totals: collections.Counter = collections.Counter()
        progress = ProgressLogger("documents")
        with ParquetStreamWriter(paths.module1_dataset, MODULE1_SCHEMA) as writer:
            for rows, stats in context.executor.map(worker, batches):
                writer.write(rows)
                totals.update(stats)
                progress.advance(len(rows))
        self._verify(totals)
        self._write_report(context, dict(totals))
        logger.success(
            "normalized {:,} documents ({:,} Franco / {:,} Egyptian changed)",
            totals["documents"],
            totals["franco_changed"],
            totals["egyptian_changed"],
        )

    @staticmethod
    def _verify(totals: collections.Counter) -> None:
        require(totals["spot_residual_emoji"] == 0, "emoji remain after removal")
        require(totals["empty_after"] == 0, "normalization emptied a document")
        require(
            totals["egyptian_double_space_documents_after"] == 0,
            "double spaces remain in the targets",
        )

    @staticmethod
    def _write_report(context: StageContext, stats: dict[str, int]) -> None:
        paths, settings = context.paths, context.settings
        table = markdown_table(
            [
                ("Franco documents changed", stats["franco_changed"]),
                ("Egyptian documents changed", stats["egyptian_changed"]),
                ("Franco emoji sequences removed", stats["franco_emoji_sequences"]),
                ("Egyptian emoji sequences removed", stats["egyptian_emoji_sequences"]),
                ("Franco documents with emoji", stats["franco_emoji_documents"]),
                ("Egyptian documents with emoji", stats["egyptian_emoji_documents"]),
                (
                    "Egyptian docs still containing Western digits (protected Latin tokens)",
                    stats["egyptian_western_digit_documents_after"],
                ),
                (
                    "Egyptian docs with double spaces after",
                    stats["egyptian_double_space_documents_after"],
                ),
                ("Residual emoji in ~1% spot check", stats["spot_residual_emoji"]),
            ],
            ("Metric", "Value"),
        )
        markdown = f"""
# Module 1 v2 - Normalization audit

Input: `{paths.relative(paths.refined_dataset)}`, output: `{paths.relative(paths.module1_dataset)}`
({stats["documents"]:,} documents, {settings.workers} workers).

Changes from v1: emoji removal no longer leaves dangling spaces; horizontal
whitespace is normalized (Unicode spaces/tabs -> space, invisible format
controls removed, runs collapsed, line edges and document ends stripped).
Line breaks and blank lines are untouched. Percent sign: source `{settings.normalization.source_percent_sign}`, target `{settings.normalization.target_percent_sign}`.

{table}

Characters: Franco {stats["franco_chars_before"]:,} -> {stats["franco_chars_after"]:,};
Egyptian {stats["egyptian_chars_before"]:,} -> {stats["egyptian_chars_after"]:,}.
"""
        payload = {"stats": stats, "config": settings.normalization.__dict__}
        write_audit(paths.module1_reports, "module1_v2_audit", payload, markdown)
