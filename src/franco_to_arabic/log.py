"""Loguru configuration shared by the CLI, the worker processes and notebooks.

The package disables its own log records on import (the loguru convention for
libraries), so importing it in a notebook stays quiet. Call
``configure_logging`` to see what is being executed.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from loguru import logger

PACKAGE_NAME = "franco_to_arabic"
DEFAULT_STAGE_LABEL = "main"

CONSOLE_FORMAT = (
    "<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | "
    "<cyan>{extra[stage]: <7}</cyan> | <level>{message}</level>"
)
FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <7} | pid={process} | "
    "{extra[stage]: <7} | {name}:{function}:{line} | {message}"
)


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Log to stderr at ``level`` and, optionally, everything to ``log_file``."""
    logger.remove()
    logger.configure(extra={"stage": DEFAULT_STAGE_LABEL})
    logger.add(sys.stderr, level=level.upper(), format=CONSOLE_FORMAT)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_file,
            level="DEBUG",
            format=FILE_FORMAT,
            rotation="20 MB",
            retention=5,
            encoding="utf-8",
        )
    logger.enable(PACKAGE_NAME)


def configure_worker_logging(level: str) -> None:
    """Pool initializer: worker processes log to stderr only."""
    configure_logging(level)


def display_path(path: Path | str) -> str:
    """Path relative to the working directory when possible (shorter logs)."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(Path.cwd()))
    except ValueError:
        return str(resolved)


@contextmanager
def log_duration(task: str) -> Iterator[None]:
    """Log the start and the duration of a task (caller shown as the source)."""
    start = time.perf_counter()
    logger.opt(depth=2).info("{} ...", task)
    yield
    elapsed = time.perf_counter() - start
    logger.opt(depth=2).info("{} finished in {:.1f}s", task, elapsed)
