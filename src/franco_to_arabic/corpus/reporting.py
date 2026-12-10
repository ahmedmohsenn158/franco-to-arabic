"""Audit reports (JSON + Markdown) and progress logging."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from ..log import display_path

DEFAULT_PROGRESS_EVERY = 50_000


def markdown_table(rows: Iterable[Sequence[Any]], header: Sequence[str]) -> str:
    """Render rows as a Markdown table; integers get thousands separators."""
    lines = [
        "| " + " | ".join(map(str, header)) + " |",
        "|" + "---|" * len(header),
    ]
    lines += [
        "| " + " | ".join(_format_cell(cell) for cell in row) + " |" for row in rows
    ]
    return "\n".join(lines)


def _format_cell(cell: Any) -> str:
    return f"{cell:,}" if isinstance(cell, int) else str(cell)


def by_count_descending(counts: dict[Any, int]) -> list[tuple[Any, int]]:
    return sorted(counts.items(), key=lambda item: -item[1])


def write_audit(
    directory: Path, name: str, payload: dict[str, Any], markdown: str
) -> None:
    """Write ``name``.json (machine-readable) and ``name``.md (for people)."""
    stamped = {"generated_at": datetime.now().astimezone().isoformat(), **payload}
    json_path = directory / f"{name}.json"
    markdown_path = directory / f"{name}.md"
    json_path.write_text(
        json.dumps(stamped, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown_path.write_text(markdown.strip() + "\n", encoding="utf-8")
    logger.info("audit written: {} (+ .json)", display_path(markdown_path))


class ProgressLogger:
    """Log every batch at DEBUG and every ``every`` items at INFO."""

    def __init__(self, unit: str, every: int = DEFAULT_PROGRESS_EVERY) -> None:
        self.unit = unit
        self.every = every
        self.count = 0
        self.batches = 0

    def advance(self, items: int) -> None:
        previous = self.count
        self.count += items
        self.batches += 1
        logger.debug(
            "batch {}: {:,} {} ({:,} total)", self.batches, items, self.unit, self.count
        )
        if self.count // self.every > previous // self.every:
            logger.info("{:,} {} processed", self.count, self.unit)
