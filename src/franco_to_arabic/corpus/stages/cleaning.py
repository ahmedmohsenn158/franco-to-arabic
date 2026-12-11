"""Stage 2 - Module 2: token-level paired cleaning of the whole corpus."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
from loguru import logger

from ...clean import DocumentResult, DocumentStatus, LineStatus, Side, clean_document
from ...log import display_path
from ...normalize import DEFAULT_CONFIG, NormalizationConfig
from ...split import group_key
from ..reporting import ProgressLogger, by_count_descending, markdown_table, write_audit
from ..streaming import Batch, ParquetStreamWriter, Reservoir, iter_batches
from .base import Stage, StageContext

DOCUMENT_SCHEMA = pa.schema(
    [
        ("ID", pa.int64()),
        ("group_key", pa.string()),
        ("status", pa.string()),
        ("reason", pa.string()),
        ("n_lines_src", pa.int32()),
        ("n_lines_tgt", pa.int32()),
        ("n_kept_clean", pa.int32()),
        ("n_kept_edited", pa.int32()),
        ("n_dropped", pa.int32()),
        ("n_edits", pa.int32()),
        ("src_chars", pa.int64()),
        ("kept_src_chars", pa.int64()),
        ("Franco_clean", pa.string()),
        ("Egyptian_clean", pa.string()),
    ]
)
LINE_SCHEMA = pa.schema(
    [
        ("ID", pa.int64()),
        ("line_idx", pa.int32()),
        ("src_gap", pa.int32()),
        ("tgt_gap", pa.int32()),
        ("status", pa.string()),
        ("reason", pa.string()),
        ("Franco", pa.string()),
        ("Egyptian", pa.string()),
        ("Franco_original", pa.string()),
        ("Egyptian_original", pa.string()),
    ]
)
EDIT_SCHEMA = pa.schema(
    [
        ("ID", pa.int64()),
        ("line_idx", pa.int32()),
        ("pair", pa.int32()),
        ("side", pa.string()),
        ("start", pa.int32()),
        ("end", pa.int32()),
        ("text", pa.string()),
        ("rule", pa.string()),
        ("confidence", pa.string()),
    ]
)
INPUT_COLUMNS = ["ID", "Franco", "Egyptian"]

# Manual validation sheets (precision target >= 95%).
EDITED_SAMPLE_SIZE = 200
DROPPED_SAMPLE_SIZE = 100
REVIEW_COLUMNS = ("correct", "reviewer_notes")

Row = dict[str, Any]


# ---------------------------------------------------------------------------
# Worker: documents -> rows
# ---------------------------------------------------------------------------


@dataclass
class CleanedBatch:
    documents: list[Row] = field(default_factory=list)
    lines: list[Row] = field(default_factory=list)
    edits: list[Row] = field(default_factory=list)


def clean_batch(
    batch: Batch, config: NormalizationConfig = DEFAULT_CONFIG
) -> CleanedBatch:
    """Worker: clean every document of a batch into document/line/edit rows."""
    cleaned = CleanedBatch()
    for doc_id, franco, egyptian in zip(
        batch["ID"], batch["Franco"], batch["Egyptian"], strict=True
    ):
        result = clean_document(franco, egyptian, config)
        cleaned.documents.append(_document_row(doc_id, franco, egyptian, result))
        cleaned.lines.extend(_line_rows(doc_id, result))
        cleaned.edits.extend(_edit_rows(doc_id, result))
    return cleaned


def _count_nonempty_lines(text: str) -> int:
    return sum(1 for line in text.split("\n") if line.strip())


def _document_row(
    doc_id: int, franco: str, egyptian: str, result: DocumentResult
) -> Row:
    statuses = collections.Counter(record.status for record in result.lines)
    return {
        "ID": doc_id,
        "group_key": group_key(franco),
        "status": result.status,
        "reason": result.reason,
        "n_lines_src": _count_nonempty_lines(franco),
        "n_lines_tgt": _count_nonempty_lines(egyptian),
        "n_kept_clean": statuses[LineStatus.KEPT_CLEAN],
        "n_kept_edited": statuses[LineStatus.KEPT_EDITED],
        "n_dropped": statuses[LineStatus.DROPPED],
        "n_edits": len(result.edits),
        "src_chars": len(franco),
        "kept_src_chars": len(result.franco) if result.franco else 0,
        "Franco_clean": result.franco,
        "Egyptian_clean": result.egyptian,
    }


def _line_rows(doc_id: int, result: DocumentResult) -> list[Row]:
    """Kept lines carry their cleaned text; dropped lines their original text."""
    rows = []
    for record in result.lines:
        kept = record.status != LineStatus.DROPPED
        unchanged = record.status == LineStatus.KEPT_CLEAN
        rows.append(
            {
                "ID": doc_id,
                "line_idx": record.line_idx,
                "src_gap": record.src_gap,
                "tgt_gap": record.tgt_gap,
                "status": record.status,
                "reason": record.reason,
                "Franco": record.franco if kept else record.franco_original,
                "Egyptian": record.egyptian if kept else record.egyptian_original,
                "Franco_original": None if unchanged else record.franco_original,
                "Egyptian_original": None if unchanged else record.egyptian_original,
            }
        )
    return rows


def _edit_rows(doc_id: int, result: DocumentResult) -> list[Row]:
    return [
        {
            "ID": doc_id,
            "line_idx": line_idx,
            "pair": edit.pair,
            "side": edit.side,
            "start": edit.start,
            "end": edit.end,
            "text": edit.text,
            "rule": edit.rule,
            "confidence": edit.confidence,
        }
        for line_idx, edit in result.edits
    ]


# ---------------------------------------------------------------------------
# Statistics and validation samples
# ---------------------------------------------------------------------------


@dataclass
class CleaningStatistics:
    """Running totals for the Module 2 audit."""

    document_status: collections.Counter = field(default_factory=collections.Counter)
    document_reason: collections.Counter = field(default_factory=collections.Counter)
    line_status: collections.Counter = field(default_factory=collections.Counter)
    line_reason: collections.Counter = field(default_factory=collections.Counter)
    edit_rule: collections.Counter = field(default_factory=collections.Counter)
    source_characters: collections.Counter = field(default_factory=collections.Counter)

    def observe(self, batch: CleanedBatch) -> None:
        for edit in batch.edits:
            self.edit_rule[(edit["rule"], edit["confidence"])] += 1
        for document in batch.documents:
            self.document_status[document["status"]] += 1
            if document["reason"]:
                self.document_reason[document["reason"]] += 1
            self.source_characters["src_total"] += document["src_chars"]
            self.source_characters[f"src_{document['status']}"] += document[
                "kept_src_chars"
            ]
        for line in batch.lines:
            self.line_status[line["status"]] += 1
            if line["reason"]:
                self.line_reason[line["reason"]] += 1

    @property
    def documents(self) -> int:
        return sum(self.document_status.values())

    @property
    def lines(self) -> int:
        return sum(self.line_status.values())

    def to_payload(self) -> dict[str, Any]:
        return {
            "documents": self.documents,
            "document_status": dict(self.document_status),
            "document_exclusion_reasons": dict(self.document_reason),
            "line_status": dict(self.line_status),
            "line_drop_reasons": dict(self.line_reason),
            "edits_by_rule": {
                f"{rule}:{conf}": n for (rule, conf), n in self.edit_rule.items()
            },
            "source_characters": dict(self.source_characters),
        }

    def to_markdown(self) -> str:
        kept = self.source_characters[f"src_{DocumentStatus.ALIGNED}"]
        total = self.source_characters["src_total"]
        edit_rows = by_count_descending(
            {f"{rule} ({conf})": n for (rule, conf), n in self.edit_rule.items()}
        )
        return f"""
# Module 2 - Token-level paired cleaning audit

{self.documents:,} documents processed.

## Documents
{markdown_table(by_count_descending(self.document_status), ("Status", "Documents"))}

## Exclusion reasons
{markdown_table(by_count_descending(self.document_reason), ("Reason", "Documents"))}

## Aligned line pairs ({self.lines:,})
{markdown_table(by_count_descending(self.line_status), ("Status", "Lines"))}

## Line drop reasons
{markdown_table(by_count_descending(self.line_reason), ("Reason", "Lines"))}

## Removal events (one row per removed span)
{markdown_table(edit_rows, ("Rule", "Spans"))}

## Retention
Source characters kept in aligned (segment-eligible) documents:
{kept:,} of {total:,} ({kept / max(1, total):.1%}).
Unaligned documents kept for document-level evaluation: {self.document_status[DocumentStatus.UNALIGNED]:,}.

Validation sheets: `validation_edited_lines.csv` ({EDITED_SAMPLE_SIZE} random edited lines),
`validation_dropped_lines.csv` ({DROPPED_SAMPLE_SIZE} random dropped lines) and
`validation_round1_documents.csv` (the 155 round-1 review documents, after cleaning).
Fill the `correct` column; the target is >= 95% correct removals.
"""


class ValidationSampler:
    """Collects the rows of the manual validation sheets while streaming."""

    def __init__(self, seed: int, round1_categories: dict[int, str]) -> None:
        self.edited: Reservoir[Row] = Reservoir(EDITED_SAMPLE_SIZE, seed)
        self.dropped: Reservoir[Row] = Reservoir(DROPPED_SAMPLE_SIZE, seed + 1)
        self.round1_categories = round1_categories
        self.round1_rows: list[Row] = []

    def observe(self, batch: CleanedBatch) -> None:
        edits_by_line: dict[tuple[int, int], list[Row]] = collections.defaultdict(list)
        edits_by_document: dict[int, list[Row]] = collections.defaultdict(list)
        for edit in batch.edits:
            edits_by_line[(edit["ID"], edit["line_idx"])].append(edit)
            edits_by_document[edit["ID"]].append(edit)
        drops_by_document: dict[int, list[str]] = collections.defaultdict(list)
        for line in batch.lines:
            if line["status"] == LineStatus.KEPT_EDITED:
                self.edited.add(
                    self._edited_row(
                        line, edits_by_line[(line["ID"], line["line_idx"])]
                    )
                )
            elif line["status"] == LineStatus.DROPPED:
                self.dropped.add(self._dropped_row(line))
                drops_by_document[line["ID"]].append(
                    f"line {line['line_idx']}: {line['reason']}"
                )
        for document in batch.documents:
            if document["ID"] in self.round1_categories:
                self.round1_rows.append(
                    self._round1_row(
                        document,
                        edits_by_document[document["ID"]],
                        drops_by_document[document["ID"]],
                    )
                )

    def _round1_row(
        self, document: Row, removed: list[Row], dropped_lines: list[str]
    ) -> Row:
        return {
            "ID": document["ID"],
            "review_category": self.round1_categories[document["ID"]],
            "status": document["status"],
            "reason": document["reason"],
            "removed_franco": _joined_edits(removed, Side.FRANCO),
            "removed_egyptian": _joined_edits(removed, Side.EGYPTIAN),
            "dropped_lines": " | ".join(dropped_lines),
            "Franco_clean": document["Franco_clean"],
            "Egyptian_clean": document["Egyptian_clean"],
        }

    @staticmethod
    def _edited_row(line: Row, removed: list[Row]) -> Row:
        return {
            "ID": line["ID"],
            "line_idx": line["line_idx"],
            "removed_franco": _joined_edits(removed, Side.FRANCO),
            "removed_egyptian": _joined_edits(removed, Side.EGYPTIAN),
            "rules": " | ".join(
                sorted({f"{e['rule']}:{e['confidence']}" for e in removed})
            ),
            "Franco_original": line["Franco_original"],
            "Egyptian_original": line["Egyptian_original"],
            "Franco_clean": line["Franco"],
            "Egyptian_clean": line["Egyptian"],
        }

    @staticmethod
    def _dropped_row(line: Row) -> Row:
        return {
            "ID": line["ID"],
            "line_idx": line["line_idx"],
            "reason": line["reason"],
            "Franco": line["Franco"],
            "Egyptian": line["Egyptian"],
        }

    def write(self, directory: Path, module1_dataset: Path) -> None:
        """Write the sheets; a sheet that already holds answers is never replaced."""
        sheets = {
            "validation_edited_lines.csv": _with_review_columns(
                pl.DataFrame(self.edited.items)
            ),
            "validation_dropped_lines.csv": _with_review_columns(
                pl.DataFrame(self.dropped.items)
            ),
        }
        if self.round1_rows:
            sheets["validation_round1_documents.csv"] = _with_review_columns(
                self._round1_sheet(module1_dataset)
            )
        for name, sheet in sheets.items():
            write_review_sheet(directory / name, sheet)

    def _round1_sheet(self, module1_dataset: Path) -> pl.DataFrame:
        """Round-1 rows with the Module 1 text the cleaning started from."""
        rows = pl.DataFrame(self.round1_rows)
        originals = (
            pl.scan_parquet(module1_dataset)
            .filter(pl.col("ID").is_in(rows["ID"].to_list()))
            .select(
                "ID",
                pl.col("Franco").alias("Franco_original"),
                pl.col("Egyptian").alias("Egyptian_original"),
            )
            .collect()
        )
        columns = rows.columns
        position = columns.index("Franco_clean")
        ordered = [
            *columns[:position],
            "Franco_original",
            "Egyptian_original",
            *columns[position:],
        ]
        return rows.join(originals, on="ID", how="left").select(ordered)


def _joined_edits(removed: list[Row], side: Side) -> str:
    return " | ".join(edit["text"] for edit in removed if edit["side"] == side)


def _with_review_columns(sheet: pl.DataFrame) -> pl.DataFrame:
    return sheet.with_columns(
        pl.lit(None, dtype=pl.String).alias(column) for column in REVIEW_COLUMNS
    )


def has_review_answers(path: Path) -> bool:
    """True if the sheet exists and its `correct` column holds any answer."""
    if not path.is_file():
        return False
    sheet = pl.read_csv(path, infer_schema_length=0)
    return "correct" in sheet.columns and sheet["correct"].drop_nulls().len() > 0


def write_review_sheet(path: Path, sheet: pl.DataFrame) -> Path:
    """Write a review sheet without ever overwriting reviewed answers.

    If ``path`` already holds answers, the new sheet goes to
    ``<name>.regenerated.csv`` next to it and a warning is logged.
    """
    target = path
    if has_review_answers(path):
        target = path.with_name(f"{path.stem}.regenerated.csv")
        logger.warning(
            "{} already has review answers; kept it and wrote the new sheet to {}",
            display_path(path),
            display_path(target),
        )
    sheet.write_csv(target)
    logger.info(
        "validation sheet written: {} ({} rows)", display_path(target), sheet.height
    )
    return target


def load_round1_categories(path: Path) -> dict[int, str]:
    """Review category of each round-1 document, or {} if the sheet is missing."""
    if not path.is_file():
        logger.warning(
            "round-1 review sheet not found, skipping: {}", display_path(path)
        )
        return {}
    sheet = pl.read_csv(path, columns=["ID", "review_category"])
    return dict(
        zip(sheet["ID"].to_list(), sheet["review_category"].to_list(), strict=True)
    )


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------


class CleaningStage(Stage):
    number = 2
    title = "Module 2 - token-level paired cleaning"

    def run(self, context: StageContext) -> None:
        paths, settings = context.paths, context.settings
        logger.info("cleaning {}", display_path(paths.module1_dataset))
        statistics = CleaningStatistics()
        sampler = ValidationSampler(
            settings.seed, load_round1_categories(paths.review_round1)
        )
        progress = ProgressLogger("documents")
        batches = iter_batches(
            paths.module1_dataset, INPUT_COLUMNS, settings.batch_size
        )
        with (
            ParquetStreamWriter(paths.module2_documents, DOCUMENT_SCHEMA) as documents,
            ParquetStreamWriter(paths.module2_lines, LINE_SCHEMA) as lines,
            ParquetStreamWriter(paths.module2_edits, EDIT_SCHEMA) as edits,
        ):
            worker = partial(clean_batch, config=settings.normalization)
            for batch in context.executor.map(worker, batches):
                documents.write(batch.documents)
                lines.write(batch.lines)
                edits.write(batch.edits)
                statistics.observe(batch)
                sampler.observe(batch)
                progress.advance(len(batch.documents))

        sampler.write(paths.module2_reports, paths.module1_dataset)
        write_audit(
            paths.module2_reports,
            "module2_audit",
            statistics.to_payload(),
            statistics.to_markdown(),
        )
        logger.success(
            "cleaned {:,} documents ({}); {:,} aligned line pairs ({})",
            statistics.documents,
            _describe(statistics.document_status),
            statistics.lines,
            _describe(statistics.line_status),
        )


def _describe(counts: collections.Counter) -> str:
    return ", ".join(f"{name}={count:,}" for name, count in by_count_descending(counts))
