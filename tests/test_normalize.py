"""Module 1 tests (cases ported from notebook 04, plus the whitespace fixes)."""

import pytest

from franco_to_arabic.normalize import (
    NormalizationConfig,
    convert_western_digits,
    normalize_egyptian_digits,
    normalize_extended_arabic_indic_digits,
    normalize_whitespace,
    remove_emojis,
    transform_egyptian,
    transform_franco,
)

ZWJ = chr(0x200D)
VS16 = chr(0xFE0F)
VS15 = chr(0xFE0E)
NBSP = chr(0x00A0)
RLM = chr(0x200F)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2026", "٢٠٢٦"),
        ("السعر 150 جنيه", "السعر ١٥٠ جنيه"),
        ("25.75", "٢٥.٧٥"),
        ("50%", "٥٠%"),
        ("H2O", "H2O"),
        ("ISO-9001", "ISO-9001"),
        ("1e-5", "1e-5"),
        ("Version 2", "Version ٢"),
        ("https://example.com/page/123", "https://example.com/page/123"),
        ("user123@example.com", "user123@example.com"),
        ("@user123 #2026", "@user123 #٢٠٢٦"),  # "#2026" is a number
        ("", ""),
    ],
)
def test_convert_western_digits(text, expected):
    assert convert_western_digits(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩"),
        ("السعر ۱۲۳ و ١٢٣", "السعر ١٢٣ و ١٢٣"),
        ("السنة ۱۴۰۶", "السنة ١٤٠٦"),
        ("٠١٢٣٤٥٦٧٨٩", "٠١٢٣٤٥٦٧٨٩"),
        ("", ""),
    ],
)
def test_extended_digits(text, expected):
    assert normalize_extended_arabic_indic_digits(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2026 و ۱۲۳ و ١٢٣", "٢٠٢٦ و ١٢٣ و ١٢٣"),
        ("H2O و AHMED158", "H2O و AHMED158"),
        ("السعر 150.75 جنيه", "السعر ١٥٠.٧٥ جنيه"),
        ("5ateeb w h maby7ebonish", "5ateeb w h maby7ebonish"),
    ],
)
def test_combined_digits(text, expected):
    assert normalize_egyptian_digits(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("😊😊😊😊😊 Hel👨" + ZWJ + "👩" + ZWJ + "👧lo 😊😊😊!", "Hello!"),
        ("i like👍🏽", "i like"),
        ("ta7ya masr 🇪🇬", "ta7ya masr"),
        ("👩" + ZWJ + "💻", ""),
        ("1" + VS16 + "⃣", ""),
        ("Call me at 1😊23", "Call me at 123"),
        ("A" + ZWJ + "B", "A" + ZWJ + "B"),
        ("A" + VS16 + "B", "A" + VS16 + "B"),
        ("A" + VS15 + "B", "A" + VS15 + "B"),
        ("✈" + VS16, ""),
        ("Hello 😊 World 👩" + ZWJ + "💻!", "Hello World!"),
        ("حلو 😊\nجداً", "حلو\nجداً"),
        ("© 2024 حقوق", "2024 حقوق"),
        ("", ""),
    ],
)
def test_remove_emojis_without_dangling_spaces(text, expected):
    assert remove_emojis(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("a  b", "a b"),
        ("a" + NBSP + "b\tc", "a b c"),
        ("  line one  \n\n  line two ", "line one\n\nline two"),
        ("x" + RLM + "y", "xy"),
        ("a\r\nb", "a\nb"),
        ("\n\nfirst\n\n\nsecond\n\n", "first\n\n\nsecond"),
    ],
)
def test_normalize_whitespace(text, expected):
    assert normalize_whitespace(text) == expected


def test_transform_franco():
    assert transform_franco("HELLO 😊 WORLD!") == "hello world!"
    assert transform_franco("ANA 3AYEZ NLP 👍") == "ana 3ayez nlp"
    assert transform_franco("CMPS454-NLP و عَرَبِي") == "cmps454-nlp و عَرَبِي"


def test_transform_egyptian():
    assert transform_egyptian("السعر 150 جنيه 😊") == "السعر ١٥٠ جنيه"
    assert transform_egyptian("السعر ۱۲۳ و ١٢٣") == "السعر ١٢٣ و ١٢٣"
    assert transform_egyptian("السنة 2026 والمبلغ 25.75") == "السنة ٢٠٢٦ والمبلغ ٢٥.٧٥"
    assert (
        transform_egyptian("H2O و CMPS446-Image Processing")
        == "H2O و CMPS446-Image Processing"
    )


def test_percent_sign_option():
    assert transform_egyptian("50%") == "٥٠٪"
    config = NormalizationConfig(target_percent_sign="%")
    assert transform_egyptian("50%", config) == "٥٠%"


def test_transforms_are_idempotent():
    samples = [
        "Ya Gama3a 😊  el NAHARDA\n\n7elw",
        "السعر 150 جنيه 😊 و ۱۲۳",
        "H2O  و 3D",
    ]
    for s in samples:
        assert transform_franco(transform_franco(s)) == transform_franco(s)
        assert transform_egyptian(transform_egyptian(s)) == transform_egyptian(s)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("10,000 و 12,999", "١٠،٠٠٠ و ١٢،٩٩٩"),
        (
            "3.5 و 192.168.0.1 و 30.11.2014 و 3.5.2",
            "٣.٥ و ١٩٢.١٦٨.٠.١ و ٣٠.١١.٢٠١٤ و ٣.٥.٢",
        ),
        ("قال, ليه?", "قال، ليه؟"),
        ("٣٫٥ و ١٠٬٠٠٠", "٣.٥ و ١٠،٠٠٠"),
        (
            "شوف www.x.com/?a=1,2 و https://y.org/?q=b",
            "شوف www.x.com/?a=1,2 و https://y.org/?q=b",
        ),
        ("زور www.x.com, وبعدين?", "زور www.x.com، وبعدين؟"),
        ("الموضوع #185 و #COP27", "الموضوع #١٨٥ و #COP27"),
    ],
)
def test_target_punctuation_follows_the_test_set(text, expected):
    assert transform_egyptian(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("ezayak؟ 3amel eh، ya basha", "ezayak? 3amel eh, ya basha"),
        ("el se3r ١٢٫٥ w ۱۰٬۰۰۰", "el se3r 12.5 w 10,000"),
        ('bـ 140 w kـ"naw3"', 'b 140 w k"naw3"'),
        ("3.5 w 10,000?", "3.5 w 10,000?"),
    ],
)
def test_source_symbols_follow_the_test_set(text, expected):
    assert transform_franco(text) == expected


def test_symbol_rules_can_be_switched_off():
    config = NormalizationConfig(
        normalize_source_symbols=False, normalize_target_punctuation=False
    )
    assert transform_franco("ezayak؟", config) == "ezayak؟"
    assert transform_egyptian("ليه?", config) == "ليه?"
