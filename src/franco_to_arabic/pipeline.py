"""Single entry points shared by preprocessing, evaluation and inference.

Training:  preprocess_training_pair(franco, egyptian) -> DocumentResult
Inference: preprocess_test_source(franco)             -> (normalized, DocumentPlan)
           postprocess_document(plan, unit_predictions, gap_map) -> str
"""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from .clean import DocumentResult, clean_document
from .normalize import (
    DEFAULT_CONFIG,
    NormalizationConfig,
    transform_egyptian,
    transform_franco,
)
from .segment import (
    DEFAULT_MAX_INPUT_CHARS,
    DEFAULT_MAX_UNIT_CHARS,
    DocumentPlan,
    plan_document,
    reassemble,
)

# Kept for backwards compatibility with notebooks that imported it from here.
MAX_UNIT_CHARS = DEFAULT_MAX_UNIT_CHARS


def preprocess_training_pair(
    franco: str, egyptian: str, config: NormalizationConfig = DEFAULT_CONFIG
) -> DocumentResult:
    """Module 1 + Module 2 for one raw training pair."""
    result = clean_document(
        transform_franco(franco, config), transform_egyptian(egyptian, config), config
    )
    logger.debug(
        "training pair cleaned: status={} reason={}", result.status, result.reason
    )
    return result


def preprocess_test_source(
    franco: str,
    config: NormalizationConfig = DEFAULT_CONFIG,
    max_unit_chars: int = DEFAULT_MAX_UNIT_CHARS,
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
) -> tuple[str, DocumentPlan]:
    """Normalize a hidden-test Franco document and cut it into model inputs."""
    normalized = transform_franco(franco, config)
    plan = plan_document(normalized, max_unit_chars, max_input_chars)
    logger.debug(
        "test source planned: {} chars -> {} lines, {} units",
        len(normalized),
        len(plan.units),
        len(plan.flat_units),
    )
    return normalized, plan


def postprocess_document(
    plan: DocumentPlan,
    unit_predictions: list[str],
    gap_map: dict[int, int] | None = None,
) -> str:
    """Reassemble per-unit predictions into one Egyptian document."""
    document = reassemble(plan, unit_predictions, gap_map)
    logger.debug("document reassembled from {} units", len(unit_predictions))
    return document


def load_gap_map(path: str | Path) -> dict[int, int]:
    """Load the blank-line gap map chosen by Module 3 (keys are source gaps)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    gap_map = {int(source): int(target) for source, target in data["gap_map"].items()}
    logger.info("loaded gap map ({} rule) from {}: {}", data.get("rule"), path, gap_map)
    return gap_map
