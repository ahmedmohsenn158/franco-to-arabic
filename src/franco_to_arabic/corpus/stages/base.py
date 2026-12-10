"""Common interface of the corpus stages (template method)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from loguru import logger

from ...log import log_duration
from ..settings import PipelinePaths, RunSettings
from ..streaming import ParallelExecutor


class PipelineCheckError(RuntimeError):
    """A post-condition of a stage does not hold; its outputs must not be used."""


def require(condition: bool, message: str) -> None:
    """Raise PipelineCheckError unless ``condition`` holds (not stripped by -O)."""
    if not condition:
        raise PipelineCheckError(message)


@dataclass(frozen=True)
class StageContext:
    """Dependencies injected into every stage."""

    paths: PipelinePaths
    settings: RunSettings
    executor: ParallelExecutor


class Stage(ABC):
    """One preprocessing module run over the whole corpus."""

    number: ClassVar[int]
    title: ClassVar[str]

    def execute(self, context: StageContext) -> None:
        """Run the stage with a stage label on every log record and timing."""
        with (
            logger.contextualize(stage=f"stage {self.number}"),
            log_duration(f"Stage {self.number} ({self.title})"),
        ):
            self.run(context)

    @abstractmethod
    def run(self, context: StageContext) -> None:
        """Read the previous stage's outputs and write this stage's outputs."""
