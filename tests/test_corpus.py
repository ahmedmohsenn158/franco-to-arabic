import collections
from pathlib import Path

import polars as pl
import pytest

from franco_to_arabic.corpus import STAGES, PipelinePaths
from franco_to_arabic.corpus.reporting import markdown_table
from franco_to_arabic.corpus.stages.base import PipelineCheckError, require
from franco_to_arabic.corpus.stages.cleaning import (
    has_review_answers,
    write_review_sheet,
)
from franco_to_arabic.corpus.stages.segmentation import (
    MIN_GAP_SUPPORT,
    ClusterAudit,
    RatioBounds,
    cap_duplicates,
    fit_gap_map,
    proportional_quotas,
    select_train_segments,
)
from franco_to_arabic.corpus.streaming import ParallelExecutor, Reservoir, in_sample
from franco_to_arabic.normalize import NormalizationConfig


def test_in_sample_is_stable_and_close_to_the_fraction():
    ids = range(100_000)
    chosen = [i for i in ids if in_sample(i, 0.01)]
    assert chosen == [i for i in ids if in_sample(i, 0.01)]
    assert 800 < len(chosen) < 1200
    assert all(in_sample(i, None) for i in range(10))


def test_reservoir_is_deterministic_and_bounded():
    def sample(seed):
        reservoir = Reservoir(5, seed)
        for item in range(1000):
            reservoir.add(item)
        return reservoir.items

    assert sample(1) == sample(1)
    assert len(sample(1)) == 5
    assert sample(1) != sample(2)


def test_markdown_table_formats_integers():
    table = markdown_table([("a", 1234), ("b", "x")], ("Name", "Value"))
    assert table.splitlines() == [
        "| Name | Value |",
        "|---|---|",
        "| a | 1,234 |",
        "| b | x |",
    ]


def test_parallel_executor_keeps_input_order():
    batches = [[i, i] for i in range(20)]
    assert list(ParallelExecutor(workers=2).map(sum, batches)) == [
        2 * i for i in range(20)
    ]


def test_pipeline_paths_for_sample_runs(tmp_path: Path):
    paths = PipelinePaths.for_run(tmp_path, sample=True)
    assert paths.module1_dataset.parent.name == "sample"
    assert paths.refined_dataset.parent.name == "interim"  # input is never sampled
    assert (
        paths.segments("train")
        == tmp_path / "data/processed/sample/train_segments.parquet"
    )
    paths.create_directories()
    assert paths.module3_reports.is_dir()


def test_stage_registry_is_ordered():
    assert sorted(STAGES) == [1, 2, 3]
    assert all(stage.number == number for number, stage in STAGES.items())


def test_require_raises_a_pipeline_error():
    require(True, "fine")
    with pytest.raises(PipelineCheckError, match="broken"):
        require(False, "broken")


def test_ratio_bounds_and_cluster_audit():
    segments = pl.LazyFrame(
        {
            "src_len": [100] * 98 + [5, 100],
            "ratio": [0.8] * 98 + [1.0, 3.0],
            "level": ["line"] * 100,
            "number_as_word": [False] * 99 + [True],
            "list_marker_dropped": [False] * 100,
            "separator_spacing_mismatch": [True] * 50 + [False] * 50,
        }
    )
    bounds = RatioBounds.fit(segments)
    assert bounds.long[0] == pytest.approx(0.8)
    audit = ClusterAudit.measure(segments, bounds)
    assert audit.counts["segments"] == 100
    # 1% is not rarer than 1%; 0% is; 50% is common.
    assert audit.dropped_from_train == ["list_marker_dropped"]
    assert audit.decision("separator_spacing_mismatch") == "kept"


def test_fit_gap_map_needs_support():
    counts = {
        0: collections.Counter({0: MIN_GAP_SUPPORT}),
        1: collections.Counter({0: 40, 1: 60}),  # under-supported -> identity
    }
    assert fit_gap_map(counts) == {0: 0, 1: 1}


def test_normalization_config_rejects_unknown_percent_sign():
    with pytest.raises(ValueError, match="percent"):
        NormalizationConfig(target_percent_sign="pct")


def test_review_sheet_with_answers_is_never_overwritten(tmp_path: Path):
    path = tmp_path / "validation_edited_lines.csv"
    blank = pl.DataFrame({"ID": [1, 2], "correct": [None, None]}, strict=False)
    assert write_review_sheet(path, blank) == path
    assert not has_review_answers(path)

    pl.DataFrame({"ID": [1, 2], "correct": ["1", None]}).write_csv(path)
    regenerated = write_review_sheet(path, blank)
    assert regenerated.name == "validation_edited_lines.regenerated.csv"
    assert pl.read_csv(path)["correct"].to_list() == [1, None]


def test_proportional_quotas_keep_the_majority_target():
    quotas = proportional_quotas({"أبيض": 7316, "ابيض": 220, '"أبيض': 8}, 20)
    assert quotas == {"أبيض": 19, "ابيض": 1, '"أبيض': 0}
    assert (
        sum(
            proportional_quotas(
                {"أ.": 135, "إيه.": 49, "آي.": 14, "ا.": 5}, 20
            ).values()
        )
        == 20
    )
    assert proportional_quotas({"a": 3, "b": 2}, 20) == {"a": 3, "b": 2}


def _segments(rows: list[tuple[str, str, int]]) -> pl.LazyFrame:
    records = []
    for franco, egyptian, copies in rows:
        for _ in range(copies):
            records.append((len(records), 0, 0, franco, egyptian, len(franco)))
    return pl.DataFrame(
        records,
        schema=["ID", "line_idx", "seg_idx", "Franco", "Egyptian", "src_len"],
        orient="row",
    ).lazy()


def test_duplicate_cap_removes_segments_not_sources():
    segments = _segments(
        [
            ("ya nhar", "يا نهار أبيض", 30),
            ("ya nhar", "يا نهار ابيض", 3),
            ("salam", "سلام", 2),
        ]
    )
    capped, sources, removed = cap_duplicates(segments, 10)
    counts = dict(capped.collect().group_by("Egyptian").len().iter_rows())
    assert counts == {"يا نهار أبيض": 9, "يا نهار ابيض": 1, "سلام": 2}
    assert (sources, removed) == (1, 23)
    assert cap_duplicates(segments, None)[2] == 0


def test_train_selection_drops_long_segments_then_caps():
    segments = _segments([("x" * 600, "س", 1), ("ok", "اوكي", 5)])
    selected, selection = select_train_segments(segments, 512, 3)
    assert selected.collect().height == 3
    assert (selection.too_long, selection.duplicates_removed) == (1, 2)
