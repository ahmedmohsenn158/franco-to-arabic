"""Run settings and file locations of the corpus preprocessing pipeline."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field
from pathlib import Path

from ..normalize import DEFAULT_CONFIG, NormalizationConfig
from ..segment import DEFAULT_MAX_INPUT_CHARS, DEFAULT_MAX_UNIT_CHARS
from ..split import DEFAULT_SEED

SAMPLE_FOLDER = "sample"
# At most this many train segments share one Franco text (targets kept in proportion).
DEFAULT_DUPLICATE_CAP = 20


def default_workers() -> int:
    return max(1, mp.cpu_count() - 1)


@dataclass(frozen=True)
class RunSettings:
    """Everything a stage needs to know about the current run."""

    sample_fraction: float | None = None  # e.g. 0.01 for a stable 1% dry run
    workers: int = field(default_factory=default_workers)
    batch_size: int = 2000
    max_unit_chars: int = DEFAULT_MAX_UNIT_CHARS
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
    duplicate_cap: int | None = DEFAULT_DUPLICATE_CAP
    seed: int = DEFAULT_SEED
    normalization: NormalizationConfig = DEFAULT_CONFIG
    log_level: str = "INFO"

    @property
    def is_sample(self) -> bool:
        return bool(self.sample_fraction)


@dataclass(frozen=True)
class PipelinePaths:
    """Inputs and outputs of every stage. Sample runs write to */sample/."""

    root: Path
    refined_dataset: Path
    module1_dataset: Path
    module2_documents: Path
    module2_lines: Path
    module1_reports: Path
    module2_reports: Path
    module3_reports: Path
    processed: Path
    review_round1: Path

    @classmethod
    def for_run(cls, root: Path, sample: bool) -> PipelinePaths:
        suffix = SAMPLE_FOLDER if sample else ""
        interim = root / "data" / "interim" / suffix
        reports = root / "reports" / "preprocessing" / suffix
        return cls(
            root=root,
            refined_dataset=root / "data" / "interim" / "dataset_refined.parquet",
            module1_dataset=interim / "dataset_module1_v2.parquet",
            module2_documents=interim / "module2_documents.parquet",
            module2_lines=interim / "module2_lines.parquet",
            module1_reports=reports / "module1_v2",
            module2_reports=reports / "module2",
            module3_reports=reports / "module3",
            processed=root / "data" / "processed" / suffix,
            review_round1=root
            / "reports"
            / "preprocessing"
            / "module2"
            / "module2_manual_review_documents_round1.csv",
        )

    @property
    def module2_edits(self) -> Path:
        return self.module2_reports / "module2_edits.parquet"

    @property
    def gap_map(self) -> Path:
        return self.processed / "gap_map.json"

    def segments(self, split: str) -> Path:
        return self.processed / f"{split}_segments.parquet"

    def documents(self, split: str) -> Path:
        return self.processed / f"{split}_documents.parquet"

    def create_directories(self) -> None:
        for directory in (
            self.module1_dataset.parent,
            self.module1_reports,
            self.module2_reports,
            self.module3_reports,
            self.processed,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def relative(self, path: Path) -> Path:
        """Path relative to the project root, for reports."""
        return path.relative_to(self.root)
