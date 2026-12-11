"""Segmentation, reassembly, metrics and split tests."""

from franco_to_arabic.metrics import evaluate
from franco_to_arabic.pipeline import postprocess_document, preprocess_test_source
from franco_to_arabic.segment import (
    join_layout,
    merge_gaps_after_drop,
    plan_document,
    reassemble,
    segment_line_pair,
    split_layout,
    split_long_unit,
    split_sentences,
)
from franco_to_arabic.split import assign_splits, group_key


def test_layout_round_trip():
    doc = "first\n\nsecond\nthird\n\n\nfourth"
    lines, gaps = split_layout(doc)
    assert lines == ["first", "second", "third", "fourth"]
    assert gaps == [0, 1, 0, 2]
    assert join_layout(lines, gaps) == doc


def test_merge_gaps_after_drop():
    assert merge_gaps_after_drop([0, 1, 0, 2], [True, False, True, True]) == [0, 1, 2]
    assert merge_gaps_after_drop([0, 1, 0], [False, True, True]) == [0, 0]


def test_sentence_split_and_segmentation():
    sents, seps = split_sentences("awel gomla. tany gomla! talet?")
    assert sents == ["awel gomla.", "tany gomla!", "talet?"]
    assert seps == [" ", " "]
    src = "a" * 250 + ". " + "b" * 250 + "."
    tgt = "ا" * 200 + ". " + "ب" * 200 + "."
    segments = segment_line_pair(src, tgt)
    assert [level for *_, level in segments] == ["sentence", "sentence"]
    assert segment_line_pair("short", "قصير") == [("short", "قصير", "line")]
    assert segment_line_pair(src, "ا" * 400)[0][2] == "long_line"


def test_plan_and_reassemble_round_trip():
    doc = "line one\n\n" + "x" * 300 + ". " + "y" * 300 + ".\nlast"
    plan = plan_document(doc)
    assert len(plan.flat_units) == 4
    assert reassemble(plan, plan.flat_units) == doc
    assert reassemble(plan, plan.flat_units, gap_map={1: 0, 0: 0}).count("\n\n") == 0


def test_inference_entry_point():
    normalized, plan = preprocess_test_source("ANA  3AYZA 😊 AROO7\n\nEL GAM3A")
    assert normalized == "ana 3ayza aroo7\n\nel gam3a"
    assert (
        postprocess_document(plan, ["أنا عايزة أروح", "الجامعة"])
        == "أنا عايزة أروح\n\nالجامعة"
    )


def test_metrics():
    result = evaluate(["أنت عامل إيه؟ "], [" أنت عامل ايه؟"])
    assert result["cer"] == 1 / len("أنت عامل ايه؟")
    assert result["wer"] == 1 / 3
    assert result["exact_match"] == 0.0
    assert evaluate(["abc"], ["abc"])["exact_match"] == 1.0
    # inner whitespace counts
    assert evaluate(["a  b"], ["a b"])["cer"] > 0


def test_group_key_and_split_determinism():
    assert group_key("Ana  3AYEZ\nel gam3a") == group_key("ana 3ayez el gam3a")
    keys = [f"k{i}" for i in range(100_000)]
    a = assign_splits(keys)
    b = assign_splits(list(reversed(keys)))
    assert a == b
    counts = {
        name: sum(v == name for v in a.values())
        for name in ("train", "dev_select", "dev_final")
    }
    assert 1_800 < counts["dev_select"] < 2_200
    assert 1_800 < counts["dev_final"] < 2_200


def test_split_of_a_key_does_not_depend_on_other_keys():
    keys = [f"k{i}" for i in range(5_000)]
    full = assign_splits(keys)
    changed = assign_splits(keys[:2_500] + [f"new{i}" for i in range(300)])
    assert all(changed[k] == full[k] for k in keys[:2_500])
    assert assign_splits(keys, seed=1) != full


def test_long_units_are_cut_at_a_space_and_rebuilt():
    assert split_long_unit("aaa bbb, ccc ddd eee", 10) == (
        ["aaa bbb,", "ccc ddd", "eee"],
        [" ", " "],
    )
    assert split_long_unit("aaa bbb ccc ddd eee", 10) == (
        ["aaa bbb", "ccc ddd", "eee"],
        [" ", " "],
    )
    assert split_long_unit("x" * 25, 10) == (["x" * 10, "x" * 10, "x" * 5], ["", ""])
    assert split_long_unit("short", 10) == (["short"], [])
    doc = "ana hena. " + " ".join(["kalam, keteer"] * 60) + "\n\nsalam"
    plan = plan_document(doc, max_chars=400, max_input_chars=512)
    assert max(len(unit) for unit in plan.flat_units) <= 512
    assert len(plan.flat_units) == 4
    assert reassemble(plan, plan.flat_units) == doc
