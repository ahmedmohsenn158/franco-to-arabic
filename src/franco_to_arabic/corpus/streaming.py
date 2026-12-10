"""Memory-bounded streaming: parquet batches in, parallel work, parquet out.

The corpus (~2 GB of text) does not fit comfortably in memory, so every stage
reads record batches, processes them in a worker pool with a bounded number
of batches in flight, and appends the results to parquet files.
"""

from __future__ import annotations

import collections
import multiprocessing as mp
import random
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Generic, Self, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from ..log import configure_worker_logging, display_path

Batch = dict[str, list[Any]]
T = TypeVar("T")
R = TypeVar("R")

# Multiplicative hash for a stable, order-independent ID sample.
_SAMPLE_MULTIPLIER = 2_654_435_761
_SAMPLE_MODULUS = 1_000_003
# Batches submitted per worker before the oldest result is awaited.
_IN_FLIGHT_PER_WORKER = 2


def in_sample(doc_id: int, fraction: float | None) -> bool:
    """Deterministic membership of a document in a sample of ``fraction``."""
    if not fraction:
        return True
    return (doc_id * _SAMPLE_MULTIPLIER % _SAMPLE_MODULUS) / _SAMPLE_MODULUS < fraction


def iter_batches(
    path: Path, columns: list[str], batch_size: int, sample: float | None = None
) -> Iterator[Batch]:
    """Yield dict-of-lists batches, optionally sampled by a stable ID hash."""
    logger.debug(
        "reading {} (columns={}, batch_size={:,})",
        display_path(path),
        columns,
        batch_size,
    )
    for record_batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, columns=columns
    ):
        data = record_batch.to_pydict()
        if sample:
            keep = [
                i for i, doc_id in enumerate(data["ID"]) if in_sample(doc_id, sample)
            ]
            data = {name: [values[i] for i in keep] for name, values in data.items()}
        if data["ID"]:
            yield data


class ParquetStreamWriter:
    """Append lists of row dicts to a parquet file with a fixed schema."""

    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self.path = path
        self.schema = schema
        self.rows = 0
        self._writer = pq.ParquetWriter(path, schema, compression="zstd")

    def write(self, rows: list[dict[str, Any]]) -> None:
        if rows:
            self._writer.write_table(pa.Table.from_pylist(rows, schema=self.schema))
            self.rows += len(rows)

    def close(self) -> None:
        self._writer.close()
        logger.info("wrote {:,} rows to {}", self.rows, display_path(self.path))

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class Reservoir(Generic[T]):
    """Uniform random sample of fixed size from a stream (reservoir sampling)."""

    def __init__(self, size: int, seed: int) -> None:
        self.size = size
        self.items: list[T] = []
        self.seen = 0
        self._rng = random.Random(seed)

    def add(self, item: T) -> None:
        self.seen += 1
        if len(self.items) < self.size:
            self.items.append(item)
            return
        slot = self._rng.randrange(self.seen)
        if slot < self.size:
            self.items[slot] = item


class ParallelExecutor:
    """Ordered, memory-bounded parallel map over a stream of batches."""

    def __init__(self, workers: int, log_level: str = "INFO") -> None:
        self.workers = workers
        self.log_level = log_level

    def map(self, func: Callable[[T], R], items: Iterable[T]) -> Iterator[R]:
        """Apply ``func`` in worker processes; results keep the input order."""
        context = mp.get_context("spawn")
        max_in_flight = self.workers * _IN_FLIGHT_PER_WORKER
        logger.debug(
            "starting {} workers (max {} batches in flight)",
            self.workers,
            max_in_flight,
        )
        with context.Pool(
            self.workers,
            initializer=configure_worker_logging,
            initargs=(self.log_level,),
        ) as pool:
            pending: collections.deque = collections.deque()
            for item in items:
                pending.append(pool.apply_async(func, (item,)))
                if len(pending) >= max_in_flight:
                    yield pending.popleft().get()
            while pending:
                yield pending.popleft().get()
