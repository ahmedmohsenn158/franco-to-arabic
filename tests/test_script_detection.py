"""Tokenizer and special-sequence tests (cases ported from notebook 05)."""

import pytest

from franco_to_arabic.script_detection import (
    arabic_lookup_key,
    extract_candidate_tokens,
    find_special_sequence_spans,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("felدرس dah", [("felدرس", "mixed"), ("dah", "latin")]),
        (
            "مرحبا يا friend",
            [("مرحبا", "arabic"), ("يا", "arabic"), ("friend", "latin")],
        ),
        ("café و HELLO", [("café", "latin"), ("و", "arabic"), ("HELLO", "latin")]),
        ("H2O و GPT-4", [("H2O", "latin"), ("و", "arabic"), ("GPT-4", "latin")]),
        ("بِس", [("بِس", "arabic")]),
        ("مُحَمَّد", [("مُحَمَّد", "arabic")]),
        ("بِسْمِ اللهِ", [("بِسْمِ", "arabic"), ("اللهِ", "arabic")]),
        ("cafe" + chr(0x0301), [("cafe" + chr(0x0301), "latin")]),
        ("seلوك", [("seلوك", "mixed")]),
    ],
)
def test_token_classification_and_offsets(text, expected):
    tokens = extract_candidate_tokens(text)
    assert [(t["text"], t["script"]) for t in tokens] == expected
    for t in tokens:
        assert text[t["start"] : t["end"]] == t["text"]


def test_special_sequences():
    sample = (
        "Visit https://example.com/page, email test@example.com, @example_user #NLP2026"
    )
    found = find_special_sequence_spans(sample)
    assert [f["type"] for f in found] == ["url", "email", "handle", "hashtag"]
    assert found[0]["text"] == "https://example.com/page"
    tokens = extract_candidate_tokens(sample)
    assert not any(
        t["text"] in {"https", "example", "com", "page", "test"} for t in tokens
    )


def test_arabic_lookup_key_folds_variants():
    assert arabic_lookup_key("مِصْر") == arabic_lookup_key("مصر")
    assert arabic_lookup_key("أحمد") == arabic_lookup_key("احمد")
    assert arabic_lookup_key("مكتبة") == arabic_lookup_key("مكتبه")
    assert arabic_lookup_key("كبيــر") == "كبير"
