from franco_to_arabic.clusters import cluster_flags
from franco_to_arabic.normalize import (
    NormalizationConfig,
    normalize_percent_sign,
    normalize_whitespace,
    transform_egyptian,
)


def test_number_as_word():
    assert cluster_flags("men 5 doul", "من خمس دول")["number_as_word"]
    assert not cluster_flags("men 5 doul", "من ٥ دول")["number_as_word"]
    # Franco letter-numerals glued to letters are not numbers.
    assert not cluster_flags("3ala 7aga", "على حاجة")["number_as_word"]
    # Decimal and date parts are checked run by run.
    assert not cluster_flags("17/18 june 1858", "١٧/١٨ يونيو ١٨٥٨")["number_as_word"]


def test_list_marker_dropped():
    flags = cluster_flags("3. msat7'lat tbya", "مصطلحات طبية")
    assert flags["list_marker_dropped"]
    assert not flags["number_as_word"]  # the marker alone is not a number-as-word case
    assert not cluster_flags("3. msat7'lat", "٣. مصطلحات")["list_marker_dropped"]


def test_separator_spacing_mismatch():
    assert not cluster_flags("pages 39 - 67", "صفحات ٣٩ - ٦٧")[
        "separator_spacing_mismatch"
    ]
    assert not cluster_flags("17/18 june", "١٧/١٨ يونيو")["separator_spacing_mismatch"]
    assert cluster_flags("30/11/2014", "٣٠ / ١١ / ٢٠١٤")["separator_spacing_mismatch"]


def test_percent_sign_folding():
    assert transform_egyptian("نسبة 25% و ٪٣") == "نسبة ٢٥% و %٣"
    assert (
        transform_egyptian("نسبة 25% و ٪٣", NormalizationConfig(percent_sign="٪"))
        == "نسبة ٢٥٪ و ٪٣"
    )
    assert (
        transform_egyptian("نسبة 25% و ٪٣", NormalizationConfig(percent_sign=None))
        == "نسبة ٢٥% و ٪٣"
    )
    assert normalize_percent_sign("٪", "%") == "%"


def test_invisible_controls_removed():
    for code_point in (0x061C, 0x200C, 0x200D, 0xFE0E, 0xFE0F):
        ch = chr(code_point)
        assert normalize_whitespace(f"٥٥٪{ch} في") == "٥٥٪ في"
