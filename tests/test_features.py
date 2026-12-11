import itertools
from collections import Counter

import polars as pl
import pytest
import regex
import torch

from franco_to_arabic.features import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    CharTokenizer,
    CharWordFeaturizer,
    SubwordTokenizer,
    Vocabulary,
    WordTokenizer,
    load_tokenizer,
)
from franco_to_arabic.features.char_word import BIES_IDS
from franco_to_arabic.features.data import Seq2SeqDataset, TokenBudgetSampler, collate
from franco_to_arabic.features.embeddings import CharWordEmbedding, make_embedding
from franco_to_arabic.features.ngrams import CharNgramWordFeaturizer
from franco_to_arabic.features.tokenizers import (
    SPACE_MARK,
    WORD_TOKEN_PATTERN,
    word_pieces,
    word_tokens,
)

FRANCO = [
    "ana 3ayez a3raf el 7aga de, 3shan keda.",
    "elly 7assal embare7 kan 7elw (gedan)!",
    "3'shan el ma3ad 3al 5 w nos?",
    "cmps454-nlp w 50%",
]
EGYPTIAN = [
    "أنا عايز أعرف الحاجة دي، عشان كده.",
    "اللي حصل امبارح كان حلو (جدًا)!",
    "عشان المعاد على ٥ ونص؟",
    "عَرَبِي ٥٠٪",
]


def test_vocabulary_specials_order_and_save(tmp_path):
    vocab = Vocabulary.from_counts(Counter({"b": 2, "a": 2, "c": 1}), min_freq=2)
    assert vocab.tokens == ["<pad>", "<s>", "</s>", "<unk>", "a", "b"]
    assert vocab.id("zzz") == UNK_ID
    vocab.save(tmp_path / "v.json")
    assert Vocabulary.load(tmp_path / "v.json").tokens == vocab.tokens


@pytest.mark.parametrize("texts", [FRANCO, EGYPTIAN])
def test_char_round_trip(texts, tmp_path):
    tok = CharTokenizer.fit(texts)
    tok.save(tmp_path)
    tok = load_tokenizer(tmp_path)
    for text in texts:
        ids = tok.encode(text)
        assert len(ids) == len(text)
        assert tok.decode([BOS_ID, *ids, EOS_ID, PAD_ID]) == text


def test_char_unknown_is_dropped_on_decode():
    tok = CharTokenizer.fit(["ab"])
    assert tok.encode("axb") == [tok.vocab.id("a"), UNK_ID, tok.vocab.id("b")]
    assert tok.decode(tok.encode("axb")) == "ab"


def test_word_pieces_tile_the_text():
    for text in FRANCO + EGYPTIAN:
        pieces = word_pieces(text)
        assert pieces[0][0] == 0 and pieces[-1][1] == len(text)
        assert all(a[1] == b[0] for a, b in itertools.pairwise(pieces))
    assert word_tokens("3'shan el-7aga, ok") == [
        f"{SPACE_MARK}3'shan",
        f"{SPACE_MARK}el",
        "-",
        "7aga",
        ",",
        f"{SPACE_MARK}ok",
    ]
    # vocalized words and the tatweel stay whole
    assert word_tokens("عَرَبِي الـ") == [f"{SPACE_MARK}عَرَبِي", f"{SPACE_MARK}الـ"]


@pytest.mark.parametrize("texts", [FRANCO, EGYPTIAN])
def test_word_round_trip(texts, tmp_path):
    tok = WordTokenizer.fit(texts)
    tok.save(tmp_path)
    tok = load_tokenizer(tmp_path)
    for text in texts:
        assert tok.decode(tok.encode(text)) == text


def test_word_unknown_keeps_spacing():
    tok = WordTokenizer.fit(["ana w enta"])
    ids = tok.encode("ana zzz, enta")
    assert ids[1] == tok.vocab.id(SPACE_MARK + "<unk>") and ids[2] == UNK_ID
    assert tok.decode(ids) == "ana  enta"
    tok.unk_text = "?"
    assert tok.decode(ids) == "ana ?? enta"


def test_word_max_size_keeps_most_frequent():
    tok = WordTokenizer.fit(["a a a b b c"], max_size=6)  # 4 specials + ▁<unk> + 1
    assert len(tok) == 6 and f"{SPACE_MARK}a" in tok.vocab


def test_polars_pattern_matches_python_tokenizer():
    frame = pl.DataFrame({"t": FRANCO + EGYPTIAN})
    tokens = (
        frame.select(
            (pl.lit(" ") + pl.col("t")).str.extract_all(WORD_TOKEN_PATTERN).alias("t")
        )
        .explode("t")["t"]
        .str.replace(r"^ ", SPACE_MARK)
        .to_list()
    )
    assert tokens == [tok for text in FRANCO + EGYPTIAN for tok in word_tokens(text)]


def test_subword_round_trip_and_specials(tmp_path):
    corpus = (FRANCO + EGYPTIAN) * 50
    tok = SubwordTokenizer.fit(corpus, vocab_size=400)
    tok.save(tmp_path)
    tok = load_tokenizer(tmp_path)
    assert [tok.processor.id_to_piece(i) for i in range(4)] == [
        "<pad>",
        "<s>",
        "</s>",
        "<unk>",
    ]
    for text in FRANCO + EGYPTIAN:
        assert tok.decode([BOS_ID, *tok.encode(text), EOS_ID]) == text
    # byte fallback: a character never seen in training still decodes exactly
    assert tok.decode(tok.encode("ana ڤ")) == "ana ڤ"


def test_char_word_features_align_with_characters():
    chars = CharTokenizer.fit(FRANCO)
    words = WordTokenizer.fit(FRANCO)
    enc = CharWordFeaturizer(chars, words).encode("ana 3ayez, x")
    assert len(enc.char_ids) == len(enc.word_ids) == len(enc.bies_ids) == 12
    ana = words.vocab.id(f"{SPACE_MARK}ana")
    assert enc.word_ids[:3] == [ana] * 3
    assert enc.bies_ids[:4] == [
        BIES_IDS[t] for t in "BIEB"
    ]  # the space starts "▁3ayez"
    assert enc.bies_ids[9] == BIES_IDS["S"]  # the comma
    assert enc.word_ids[-1] == words.vocab.id(f"{SPACE_MARK}<unk>")  # unseen "x"


def test_char_ngram_context_features():
    feat = CharNgramWordFeaturizer(min_df=1, context=1).fit(
        ["3shan", "3ashan", "keda", "kda"]
    )
    x = feat.transform_sentence(["3shan", "keda", "3ashan"])
    assert x.shape == (3, 3 * feat.word_dim)
    word = feat.transform_words(["3shan", "keda", "3ashan"]).toarray()
    dense = x.toarray()
    w = feat.word_dim
    assert dense[1, w : 2 * w] == pytest.approx(0.5 * word[0])  # previous word
    assert dense[1, 2 * w :] == pytest.approx(0.5 * word[2])  # next word
    assert not dense[0, w : 2 * w].any()  # nothing before the first word
    sims = word @ word.T
    assert sims[0, 2] > sims[0, 1]  # 3shan is closer to 3ashan than to keda


def test_embeddings_onehot_vs_trainable():
    onehot = make_embedding("onehot", 6)
    out = onehot(torch.tensor([[PAD_ID, 4]]))
    assert out.shape == (1, 2, 6) and out[0, 0].sum() == 0 and out[0, 1, 4] == 1
    assert not list(onehot.parameters())
    trainable = make_embedding("trainable", 6, 16)
    assert trainable(torch.tensor([[1]])).shape == (1, 1, 16)
    hybrid = CharWordEmbedding(10, 20, 5, out_dim=32)
    ids = torch.ones(2, 7, dtype=torch.long)
    assert hybrid(ids, ids, ids).shape == (2, 7, 32)


def test_dataset_collate_and_sampler():
    chars_src, chars_tgt = CharTokenizer.fit(FRANCO), CharTokenizer.fit(EGYPTIAN)
    words = WordTokenizer.fit(FRANCO)
    ds = Seq2SeqDataset(
        FRANCO, EGYPTIAN, CharWordFeaturizer(chars_src, words), chars_tgt
    )
    batch = collate([ds[i] for i in range(len(ds))])
    assert batch["src"].shape == batch["src_word"].shape == batch["src_bies"].shape
    assert batch["tgt"][:, 0].eq(BOS_ID).all()
    assert batch["src_lengths"].tolist() == [len(t) for t in FRANCO]
    assert chars_tgt.decode(batch["tgt"][2].tolist()) == EGYPTIAN[2]

    lengths = [5, 50, 7, 48, 6, 49, 300]
    sampler = TokenBudgetSampler(lengths, max_tokens=100, seed=1)
    batches = list(sampler)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert len(b) == 1 or max(lengths[i] for i in b) * len(b) <= 100


def test_source_subwords_merge_franco_digits_with_letters():
    from franco_to_arabic.features.tokenizers import SOURCE_SENTENCEPIECE_OPTIONS

    corpus = ["3shan 7aga 3ala keda 2010"] * 300 + FRANCO * 50
    source = SubwordTokenizer.fit(
        corpus, vocab_size=380, **SOURCE_SENTENCEPIECE_OPTIONS
    )
    pieces = source.pieces("3shan")
    assert "3" not in pieces and SPACE_MARK not in pieces  # digit merged, no bare ▁
    assert any(regex.search(r"\d", p) and regex.search(r"[a-z]", p) for p in pieces)
    target = SubwordTokenizer.fit(corpus, vocab_size=380)  # target keeps split_digits
    assert all(len(p.strip(SPACE_MARK)) <= 1 for p in target.pieces("2010"))


def test_saved_files_use_unix_newlines(tmp_path):
    WordTokenizer.fit(FRANCO).save(tmp_path / "w")
    CharTokenizer.fit(FRANCO).save(tmp_path / "c")
    for path in tmp_path.rglob("*.json"):
        assert b"\r" not in path.read_bytes()
