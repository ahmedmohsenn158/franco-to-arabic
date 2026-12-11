"""Character n-gram TF-IDF word features (+ neighbouring-word context) for baseline B0.

Each Franco word is a sparse TF-IDF vector over its character 1-4-grams taken inside
word boundaries (`char_wb`, so " 3a" and "an " mark word starts and ends).  Two
spellings of one word (3shan / 3ashan / 3'shan) share most n-grams, which is what
lets the baseline map an unseen spelling to the nearest known one.  The contextual
variant concatenates the previous and next words' vectors, scaled by
`context_weight`, to disambiguate words such as "el" whose translation depends on
the neighbours.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer


class CharNgramWordFeaturizer:
    kind = "char_ngram"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 4),
        min_df: int = 2,
        max_features: int | None = 200_000,
        context: int = 1,
        context_weight: float = 0.5,
    ) -> None:
        self.context = context
        self.context_weight = context_weight
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            lowercase=False,  # Module 1 already lowercased the Franco
            sublinear_tf=True,
            dtype=np.float32,
        )

    def fit(self, words: Iterable[str]) -> CharNgramWordFeaturizer:
        """Fit on word *types* (a word list), so frequent words do not dominate idf."""
        self.vectorizer.fit(words)
        return self

    @property
    def word_dim(self) -> int:
        return len(self.vectorizer.vocabulary_)

    @property
    def dim(self) -> int:
        return self.word_dim * (1 + 2 * self.context)

    def transform_words(self, words: Sequence[str]) -> sp.csr_matrix:
        return self.vectorizer.transform(words)

    def transform_sentence(self, words: Sequence[str]) -> sp.csr_matrix:
        """One row per word: [word | previous words ... | next words ...]."""
        base = self.transform_words(words)
        n = base.shape[0]
        blocks = [base]
        for offset in range(1, self.context + 1):
            for shift in (-offset, offset):
                rows = np.arange(n) + shift
                valid = (rows >= 0) & (rows < n)
                take = sp.csr_matrix(
                    (
                        np.ones(valid.sum(), np.float32),
                        (np.flatnonzero(valid), rows[valid]),
                    ),
                    shape=(n, n),
                )
                blocks.append(self.context_weight * (take @ base))
        return sp.hstack(blocks, format="csr")

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> CharNgramWordFeaturizer:
        import joblib

        return joblib.load(path)
