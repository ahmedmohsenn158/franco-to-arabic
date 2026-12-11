"""Module 2 tests: token-level paired cleaning."""

import pytest

from franco_to_arabic.clean import (
    apply_deletions,
    clean_document,
    clean_pair,
    document_exclusion_reason,
)


@pytest.mark.parametrize(
    "franco, egyptian, franco_out, egyptian_out",
    [
        (
            "estakhdem barnameg photoshop 3ashan te3del el sowar",
            "استخدم برنامج Photoshop عشان تعدل الصور",
            "estakhdem barnameg 3ashan te3del el sowar",
            "استخدم برنامج عشان تعدل الصور",
        ),
        (
            "el zaka2 el estena3y (artificial intelligence) mohem",
            "الذكاء الاصطناعي (Artificial Intelligence) مهم",
            "el zaka2 el estena3y mohem",
            "الذكاء الاصطناعي مهم",
        ),
        (
            "zor el mawke3 www.example.com law 3ayez",
            "زور الموقع www.example.com لو عايز",
            "zor el mawke3 law 3ayez",
            "زور الموقع لو عايز",
        ),
        ("ana ba7eb مصر gedan", "أنا بحب مصر جداً", "ana ba7eb gedan", "أنا بحب جداً"),
        # diacritic-insensitive lookup; the target's own spelling is removed
        ("ana ba7eb مِصر gedan", "أنا بحب مصر جداً", "ana ba7eb gedan", "أنا بحب جداً"),
        (
            "el formula hya CO2 we H2O",
            "الصيغة هي CO2 و H2O",
            "el formula hya we",
            "الصيغة هي و",
        ),
        ("el barameg: word, excel", "البرامج: Word، Excel", "el barameg", "البرامج"),
        # numbers are not Latin: they stay on both sides
        (
            "el sana 2020 kanet so3ba",
            "السنة ٢٠٢٠ كانت صعبة",
            "el sana 2020 kanet so3ba",
            "السنة ٢٠٢٠ كانت صعبة",
        ),
        # clean pairs pass through untouched
        (
            "3and el doctor ahmed",
            "عند الدكتور أحمد",
            "3and el doctor ahmed",
            "عند الدكتور أحمد",
        ),
    ],
)
def test_paired_removal(franco, egyptian, franco_out, egyptian_out):
    result = clean_pair(franco, egyptian)
    assert result.ok, result.reason
    assert result.franco == franco_out
    assert result.egyptian == egyptian_out


def test_edits_point_at_original_text():
    franco, egyptian = "estakhdem python w excel", "استخدم Python و Excel"
    result = clean_pair(franco, egyptian)
    assert result.ok
    for edit in result.edits:
        text = franco if edit.side == "franco" else egyptian
        assert text[edit.start : edit.end] == edit.text
    assert {e.pair for e in result.edits if e.side == "franco"} == {
        e.pair for e in result.edits if e.side == "egyptian"
    }


@pytest.mark.parametrize(
    "franco, egyptian, reason",
    [
        ("felدرس dah", "في الدرس ده", "mixed_token_source"),
        ("fel درس dah", "في الدرس ده", "arabic_no_counterpart"),
        ("python w java", "Python و Java و Python", "latin_count_mismatch"),
        ("barnameg gamed", "برنامج Photoshop", "latin_no_counterpart"),
        ("python w java w python", "Python و Java و Python", "over_reduced"),
        ("odoru no ga daisuki", "踊るのが大好き", "other_script_no_counterpart"),
        ("wel-roosy - инвестор", "وبالروسي - إنفيستور", "residual_other_script"),
        ("こと w こと", "こと و بس", "other_script_count_mismatch"),
        # Fullwidth Ｘ is Latin script; its casefold is not "x".
        ("el 7arf x", "الحرف Ｘ", "latin_no_counterpart"),
        # A "%" left by a partly removed URL is a wrong symbol in the target.
        ("cc by 2.0 www.x.com", "رخصة ٢.٠%، www.x.com", "residual_wrong_symbol_target"),
        ("el sana #2026", "السنة #2026", "residual_western_digit_target"),
    ],
)
def test_unresolvable_pairs_are_rejected(franco, egyptian, reason):
    result = clean_pair(franco, egyptian)
    assert not result.ok
    assert result.reason == reason


def test_apply_deletions_fixups():
    assert apply_deletions("a (b) c", [(3, 4)]) == "a c"
    assert apply_deletions("word, next", [(0, 4)]) == "next"
    assert apply_deletions("hello X!", [(6, 7)]) == "hello!"
    with pytest.raises(ValueError):
        apply_deletions("abcdef", [(0, 3), (2, 4)])


def test_document_exclusion():
    assert document_exclusion_reason("مرحبا 123", "مرحبا ١٢٣") == "source_arabic_only"
    assert document_exclusion_reason("hello", "hello world") == "target_latin_only"
    assert (
        document_exclusion_reason("مرحبا بيك يا ahmed", "مرحبا بيك يا أحمد")
        == "source_mostly_arabic"
    )
    assert document_exclusion_reason("ahlan bik", "أهلاً بيك") is None


def test_aligned_document_drops_only_bad_lines():
    franco = "el mawdoo3 dah mohem\n\nestakhdem python\nfelدرس dah\nshokran"
    egyptian = "الموضوع ده مهم\n\nاستخدم Python\nفي الدرس ده\nشكراً"
    doc = clean_document(franco, egyptian)
    assert doc.status == "aligned"
    assert [line.status for line in doc.lines] == [
        "kept_clean",
        "kept_edited",
        "dropped",
        "kept_clean",
    ]
    assert doc.franco == "el mawdoo3 dah mohem\n\nestakhdem\nshokran"
    assert doc.egyptian == "الموضوع ده مهم\n\nاستخدم\nشكراً"


def test_unaligned_document_is_cleaned_whole():
    franco = "estakhdem python\nkol yom"
    egyptian = "استخدم Python كل يوم"
    doc = clean_document(franco, egyptian)
    assert doc.status == "unaligned"
    assert doc.franco == "estakhdem\nkol yom"
    assert doc.egyptian == "استخدم كل يوم"


def test_unaligned_document_excluded_on_failure():
    doc = clean_document("felدرس\ndah", "في الدرس ده")
    assert doc.status == "excluded"
    assert doc.reason == "unaligned_mixed_token_source"


@pytest.mark.parametrize(
    ("franco", "egyptian", "franco_out", "egyptian_out"),
    [
        # Tatweel clitic and its Franco counterpart go with the noun.
        (
            "bkteer men el-ram. w kda",
            "بكتير من الـ RAM. وكده",
            "bkteer men. w kda",
            "بكتير من. وكده",
        ),
        (
            "hi elrash bel btk, aw",
            "هي الرش بالـ Btk، أو",
            "hi elrash, aw",
            "هي الرش، أو",
        ),
        ("3la m7wr el x, f", "على محور الـ X، في", "3la m7wr, f", "على محور، في"),
        # No Franco clitic: only the target fragment is removed.
        ("el7amd (ram) kda", "الحمد الـ RAM كده", "el7amd kda", "الحمد كده"),
        # "fe" is a real word, not a clitic: kept when the target has no tatweel clitic.
        ("mawgood fe ram", "موجود في RAM", "mawgood fe", "موجود في"),
    ],
)
def test_tatweel_clitic_removed_with_noun(franco, egyptian, franco_out, egyptian_out):
    result = clean_pair(franco, egyptian)
    assert result.ok, result.reason
    assert result.franco == franco_out
    assert result.egyptian == egyptian_out


@pytest.mark.parametrize(
    "franco, egyptian, clean_franco, clean_egyptian",
    [
        (
            "el kalma Ελληνικά sa3ba",
            "الكلمة Ελληνικά صعبة",
            "el kalma sa3ba",
            "الكلمة صعبة",
        ),
        (
            "shouf el far2 byn こと w の?",
            "شوف الفرق بين こと و の؟",
            "shouf el far2 byn w?",
            "شوف الفرق بين و؟",
        ),
        # Module 1 lowercases the source, so "φ" must still pair with "Φ".
        (
            "tayaar el rotor w φs",
            "تيار الروتور و Φs",
            "tayaar el rotor w",
            "تيار الروتور و",
        ),
        ("el ra2m π mohem", "الرقم Π مهم", "el ra2m mohem", "الرقم مهم"),
        (
            "わたしはいぬがすきです。<=== ana b7b el kelab",
            "わたしはいぬがすきです。<=== انا بحب الكلاب",
            "<=== ana b7b el kelab",
            "<=== انا بحب الكلاب",
        ),
        (
            "kelmet สวัสดี ya3ny ahlan",
            "كلمة สวัสดี يعني أهلاً",
            "kelmet ya3ny ahlan",
            "كلمة يعني أهلاً",
        ),
    ],
)
def test_other_script_runs_are_removed_in_pairs(
    franco, egyptian, clean_franco, clean_egyptian
):
    result = clean_pair(franco, egyptian)
    assert result.ok, result.reason
    assert (result.franco, result.egyptian) == (clean_franco, clean_egyptian)


@pytest.mark.parametrize(
    "franco, egyptian, clean_franco, clean_egyptian",
    [
        # A run stops at a bracket, so no half bracket is left behind.
        (
            "hagmat ddos (umuc) ketir",
            "هجمات DDoS (UMUC) كتير",
            "hagmat ketir",
            "هجمات كتير",
        ),
        (
            "el morakab pla (pla/pcl) mohem",
            "المركب PLA (PLA/PCL) مهم",
            "el morakab mohem",
            "المركب مهم",
        ),
    ],
)
def test_removed_runs_do_not_cut_brackets(
    franco, egyptian, clean_franco, clean_egyptian
):
    result = clean_pair(franco, egyptian)
    assert result.ok, result.reason
    assert (result.franco, result.egyptian) == (clean_franco, clean_egyptian)


@pytest.mark.parametrize(
    "franco, egyptian, franco_out, egyptian_out",
    [
        # Braille and Gothic are other scripts, removed in pairs.
        ("el kalma ⠃⠗ mohema", "الكلمة ⠃⠗ مهمة", "el kalma mohema", "الكلمة مهمة"),
        ("lo3'et 𐌰𐍃 2adima", "لغة 𐌰𐍃 قديمة", "lo3'et 2adima", "لغة قديمة"),
        # A Roman numeral is Latin: removed with its Franco copy.
        (
            "concept Ⅱ w ba3deen",
            "كونسبت Ⅱ وبعدين",
            "concept w ba3deen",
            "كونسبت وبعدين",
        ),
    ],
)
def test_newly_covered_scripts_are_removed_in_pairs(
    franco, egyptian, franco_out, egyptian_out
):
    result = clean_pair(franco, egyptian)
    assert result.ok, result.reason
    assert (result.franco, result.egyptian) == (franco_out, egyptian_out)


def test_unaligned_deletion_leaves_no_line_edge_space():
    result = clean_document(
        'el malaf\n"test.fastq" men el folder\nw tamam',
        'الملف\n"test.fastq" من الفولدر والتمام تمام',
    )
    assert result.egyptian == "الملف\nمن الفولدر والتمام تمام"
    assert result.franco == "el malaf\nmen el folder\nw tamam"
