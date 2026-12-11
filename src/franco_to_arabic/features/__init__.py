"""Feature representations for Franco -> Egyptian transliteration.

Representations (see reports/features/feature_representations.md):
    char        CharTokenizer            one id per character (one-hot or trainable)
    word        WordTokenizer            top-K words + punctuation, ▁ marks a space
    subword_*   SubwordTokenizer         SentencePiece BPE, trained on train only
    char_word   CharWordFeaturizer       char ids + containing-word id + BIES tag
    char_ngram  CharNgramWordFeaturizer  TF-IDF char 1-4-grams per word (+ context)

Artifacts live in artifacts/features/<name>/{src,tgt}/ and are built by
scripts/build_features.py.
"""

from __future__ import annotations

from pathlib import Path

from .char_word import CharWordFeaturizer
from .tokenizers import (
    CharTokenizer,
    SubwordTokenizer,
    Tokenizer,
    WordTokenizer,
    load_tokenizer,
)
from .vocab import BOS_ID, EOS_ID, PAD_ID, SPECIAL_TOKENS, UNK_ID, Vocabulary

DEFAULT_FEATURES_DIR = Path("artifacts/features")

__all__ = [
    "BOS_ID",
    "DEFAULT_FEATURES_DIR",
    "EOS_ID",
    "PAD_ID",
    "SPECIAL_TOKENS",
    "UNK_ID",
    "CharTokenizer",
    "CharWordFeaturizer",
    "SubwordTokenizer",
    "Tokenizer",
    "Vocabulary",
    "WordTokenizer",
    "load_representation",
    "load_tokenizer",
]


def load_representation(
    name: str, root: str | Path = DEFAULT_FEATURES_DIR
) -> tuple[Tokenizer | CharWordFeaturizer, Tokenizer]:
    """(source encoder, target tokenizer) for a representation name.

    char_word keeps the character target; its source adds the word-level ids.
    """
    root = Path(root)
    if name == "char_word":
        source = CharWordFeaturizer(
            load_tokenizer(root / "char" / "src"), load_tokenizer(root / "word" / "src")
        )
        return source, load_tokenizer(root / "char" / "tgt")
    return load_tokenizer(root / name / "src"), load_tokenizer(root / name / "tgt")
