"""Runs the selected stages in order with shared, injected dependencies."""

from __future__ import annotations

from collections.abc import Iterable

from loguru import logger

from ..log import log_duration
from .settings import PipelinePaths, RunSettings
from .stages import (
    CleaningStage,
    NormalizationStage,
    SegmentationStage,
    Stage,
    StageContext,
)
from .streaming import ParallelExecutor

# Registry: a new stage only needs a Stage subclass and an entry here.
STAGES: dict[int, Stage] = {
    stage.number: stage
    for stage in (NormalizationStage(), CleaningStage(), SegmentationStage())
}


def run_pipeline(
    stage_numbers: Iterable[int], paths: PipelinePaths, settings: RunSettings
) -> None:
    """Run the requested stages in ascending order."""
    selected = sorted(set(stage_numbers))
    unknown = [number for number in selected if number not in STAGES]
    if unknown:
        raise ValueError(f"unknown stages {unknown}; available: {sorted(STAGES)}")

    paths.create_directories()
    context = StageContext(
        paths=paths,
        settings=settings,
        executor=ParallelExecutor(settings.workers, settings.log_level),
    )
    logger.info(
        "running stages {} ({}, {} workers, batch size {:,})",
        selected,
        f"{settings.sample_fraction:.1%} sample"
        if settings.is_sample
        else "full corpus",
        settings.workers,
        settings.batch_size,
    )
    with log_duration("preprocessing pipeline"):
        for number in selected:
            STAGES[number].execute(context)
