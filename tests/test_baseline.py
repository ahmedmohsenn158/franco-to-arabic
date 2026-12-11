import polars as pl
import pytest

from franco_to_arabic.baseline import B0Baseline, join_units, split_units
from franco_to_arabic.features.ngrams import CharNgramWordFeaturizer

PAIRS = (
    [("ana 3ayez aroo7", "أنا عايز أروح")] * 40
    + [("3shan keda", "عشان كده")] * 30
    + [("el bet kebeer", "البيت كبير")] * 40  # el merges: not aligned
    + [("el kebeer", "ال كبير")] * 5  # the rare aligned form teaches el -> ال
    + [("bet kebeer", "بيت كبير")] * 5
    + [("mesh keda", "مش كدة")] * 120  # keda's spelling depends on the context
    + [("keda ya 3am", "كده يا عم")] * 200
    + [("sana 2010", "سنة ٢٠١٠")] * 5
    + [("ezayak?", "إزيك؟")] * 5
)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("b0") / "train_segments.parquet"
    pl.DataFrame(
        {"Franco": [f for f, _ in PAIRS], "Egyptian": [e for _, e in PAIRS]}
    ).write_parquet(path)
    words = sorted({w for f, _ in PAIRS for w in f.split()})
    featurizer = CharNgramWordFeaturizer(min_df=1, max_features=None).fit(words)
    return B0Baseline(
        featurizer, nn_min_count=1, ctx_min_count=50, attach_top=50, seed=0
    ).fit(path)


def test_split_and_join_round_trip():
    text = "ana 3ayez, keda? (ah) 100%"
    units = split_units(text)
    assert units[0] == (True, "ana") and units[2] == (False, ",")
    assert join_units(units) == text


def test_dictionary_translates_known_words(model):
    model.use_context = False
    assert model.translate(["ana 3ayez aroo7", "ezayak?"]) == [
        "أنا عايز أروح",
        "إزيك؟",
    ]


def test_unknown_spelling_uses_nearest_word_and_numbers_become_arabic(model):
    model.use_context = False
    assert model.translate(["3ashan 3ayeez", "sana 1999"]) == ["عشان عايز", "سنة ١٩٩٩"]


def test_proclitic_joins_the_next_word(model):
    assert "el" in model.attach and "ana" not in model.attach
    model.use_context = False
    assert model.translate(["el bet kebeer", "el-bet"]) == ["البيت كبير", "البيت"]
    model.dictionary["nas"] = "الناس"  # a translation that already has the article
    assert model.translate(["el nas"]) == ["الناس"]
    del model.dictionary["nas"]


def test_context_classifier_picks_the_spelling(model):
    assert "keda" in model.classifiers
    model.use_context = False
    assert model.translate(["mesh keda"]) == ["مش كده"]  # majority spelling
    model.use_context = True
    assert model.translate(["mesh keda", "keda ya 3am"]) == ["مش كدة", "كده يا عم"]


def test_documents_and_save_load(model, tmp_path):
    model.use_context = True
    doc = "ana 3ayez aroo7\n\nmesh keda"
    assert model.translate_documents([doc], {1: 1}) == ["أنا عايز أروح\n\nمش كدة"]
    model.save(tmp_path / "b0.joblib")
    loaded = B0Baseline.load(tmp_path / "b0.joblib")
    assert loaded.translate(["3shan keda"]) == ["عشان كده"]
