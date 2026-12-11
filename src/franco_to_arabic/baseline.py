"""Baseline B0: word dictionary + character n-gram nearest neighbour (+ context).

How it translates one unit (a line or sentence of Franco):

1. Split it into words and punctuation marks, exactly as the word representation
   (R4) does, remembering which tokens follow a space.
2. A token seen in training takes its most frequent Egyptian translation.  The
   dictionary is counted on training segments whose two sides have the same number of
   tokens, so the i-th Franco token is paired with the i-th Egyptian token.
3. An unseen word takes the translation of its nearest dictionary word by cosine
   similarity of character 1-4-gram TF-IDF vectors (representation R3), so a new
   spelling such as "3ashaaan" lands on "3ashan".  An unseen number is written in
   Arabic-Indic digits and an unseen mark goes through the punctuation table.
4. A word whose translation is a proclitic that Egyptian text almost never writes on
   its own (el -> ال, w -> و, b -> ب) is joined to the next word: "el nady" ->
   "النادي".  The rule is learned: a translation joins when the Egyptian training text
   contains it as a standalone word less than `attach_ratio` times as often as the
   Franco text contains the words that translate to it.
5. B0+ctx only: for frequent words with several common translations (ana -> أنا / انا,
   fe -> في / فى), a logistic-regression classifier over the n-gram vectors of the
   previous and next words picks the translation.  A classifier is kept only when it
   beats the majority translation on held-out occurrences.

Its known limits (no splitting of words or other merges, and alignment from only the
equal-length segments) are what the neural models address.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from loguru import logger
from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression
from tqdm.auto import tqdm

from .features.ngrams import CharNgramWordFeaturizer
from .features.tokenizers import SPACE_MARK, WORD_TOKEN_PATTERN, word_tokens

PUNCTUATION = str.maketrans({"%": "٪", ",": "،", "?": "؟", ";": "؛"})
DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def split_units(text: str) -> list[tuple[bool, str]]:
    """(follows a space, token) pairs; the first token counts as following a space."""
    return [
        (token.startswith(SPACE_MARK), token.removeprefix(SPACE_MARK))
        for token in word_tokens(text)
    ]


def join_units(units: Sequence[tuple[bool, str]]) -> str:
    return "".join(
        (" " if spaced else "") + token for spaced, token in units
    ).removeprefix(" ")


def _tokens(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .str.extract_all(WORD_TOKEN_PATTERN)
        .list.eval(pl.element().str.strip_chars_start(" "))
    )


def aligned_tokens(path: str | Path, limit: int | None = None) -> pl.LazyFrame:
    """Training segments with equal token counts, as src / tgt token lists."""
    frame = pl.scan_parquet(path).select("Franco", "Egyptian")
    if limit:
        frame = frame.head(limit)
    return (
        frame.select(src=_tokens("Franco"), tgt=_tokens("Egyptian"))
        .filter(pl.col("src").list.len() == pl.col("tgt").list.len())
        .filter(pl.col("src").list.len() > 0)
    )


class B0Baseline:
    def __init__(
        self,
        featurizer: CharNgramWordFeaturizer,
        *,
        nn_min_count: int = 2,
        nn_pool: int = 200_000,
        attach_ratio: float = 0.2,
        attach_max_len: int = 3,
        attach_top: int = 300,
        context: bool = True,
        ctx_words: int = 300,
        ctx_min_count: int = 500,
        ctx_max_share: float = 0.9,
        ctx_candidates: int = 4,
        ctx_min_share: float = 0.05,
        ctx_min_similarity: float = 50.0,
        ctx_samples: int = 4000,
        seed: int = 454,
    ) -> None:
        self.featurizer = featurizer
        self.nn_min_count = nn_min_count
        self.nn_pool = nn_pool
        self.attach_ratio = attach_ratio
        self.attach_max_len = attach_max_len
        self.attach_top = attach_top
        self.attach: set[str] = set()
        self.context = context
        self.ctx_words = ctx_words
        self.ctx_min_count = ctx_min_count
        self.ctx_max_share = ctx_max_share
        self.ctx_candidates = ctx_candidates
        self.ctx_min_share = ctx_min_share
        self.ctx_min_similarity = ctx_min_similarity
        self.ctx_samples = ctx_samples
        self.seed = seed
        self.use_context = context
        self.dictionary: dict[str, str] = {}
        self.classifiers: dict[str, LogisticRegression] = {}
        self.stats: dict[str, float] = {}
        self._pool_words: list[str] = []
        self._pool_matrix: sp.csr_matrix | None = None
        self._nn_cache: dict[str, str] = {}

    # ------------------------------------------------------------------ fitting
    def fit(self, train_path: str | Path, limit: int | None = None) -> B0Baseline:
        aligned = aligned_tokens(train_path, limit).collect()
        total = (
            pl.scan_parquet(train_path).select(pl.len()).collect().item()
            if not limit
            else limit
        )
        logger.info(
            "B0: {:,} of {:,} training segments have equal token counts ({:.1%})",
            aligned.height,
            total,
            aligned.height / max(total, 1),
        )
        pairs = (
            aligned.select("src", "tgt")
            .explode("src", "tgt")
            .group_by("src", "tgt")
            .len()
            .sort(["src", "len", "tgt"], descending=[False, True, False])
        )
        per_word = pairs.group_by("src", maintain_order=True).agg(
            best=pl.col("tgt").first(),
            best_count=pl.col("len").first(),
            count=pl.col("len").sum(),
        )
        self.dictionary = dict(zip(per_word["src"], per_word["best"]))
        self.stats = {
            "aligned_segments": aligned.height,
            "aligned_share": round(aligned.height / max(total, 1), 4),
            "aligned_tokens": int(pairs["len"].sum()),
            "dictionary_words": len(self.dictionary),
            "dictionary_token_accuracy": round(
                float(per_word["best_count"].sum() / per_word["count"].sum()), 4
            ),
        }
        logger.info(
            "B0: dictionary of {:,} Franco tokens; the most frequent translation is "
            "right for {:.1%} of aligned training tokens",
            len(self.dictionary),
            self.stats["dictionary_token_accuracy"],
        )
        self._build_pool(per_word)
        self._fit_attachments(train_path, limit, per_word)
        if self.context:
            self._fit_context(aligned, pairs, per_word)
        return self

    def _build_pool(self, per_word: pl.DataFrame) -> None:
        pool = (
            per_word.filter(
                (pl.col("count") >= self.nn_min_count)
                & pl.col("src").str.contains(r"\p{L}")
            )
            .sort("count", descending=True)
            .head(self.nn_pool)
        )
        self._pool_words = pool["src"].to_list()
        self._pool_matrix = self.featurizer.transform_words(self._pool_words).tocsr()
        self._nn_cache = {}
        logger.info(
            "B0: nearest-neighbour pool of {:,} known words", len(self._pool_words)
        )

    def _fit_attachments(
        self, train_path: str | Path, limit: int | None, per_word: pl.DataFrame
    ) -> None:
        """Learn which translations are proclitics that join the following word.

        A translation t (without a trailing tatweel) joins when, in the Egyptian
        training text, it rarely stands alone (standalone / Franco uses <
        attach_ratio) but often starts a longer word (prefixed / Franco uses >=
        0.5), as ال and و do and إلى does not.  Only the `attach_top` most frequent
        Franco words are candidates: proclitics are among the most common words,
        and rarer ones (deen -> دين) pass the test only because Franco writes
        "el deen" for الدين.
        """
        short = (
            per_word.sort("count", descending=True)
            .head(self.attach_top)
            .filter(
                (
                    pl.col("best").str.strip_chars_end("ـ").str.len_chars()
                    <= self.attach_max_len
                )
                & pl.col("best").str.contains(r"\p{Arabic}")
                & pl.col("src").str.contains(r"\p{L}")
            )
            .select("src", stem=pl.col("best").str.strip_chars_end("ـ"))
        )
        frame = pl.scan_parquet(train_path).select("Franco", "Egyptian")
        if limit:
            frame = frame.head(limit)
        stems = short["stem"].unique()

        franco = (
            frame.select(token=_tokens("Franco"))
            .explode("token")
            .filter(pl.col("token").is_in(short["src"].implode()))
            .group_by("token")
            .len(name="franco")
            .collect(engine="streaming")
        )
        egyptian = frame.select(token=_tokens("Egyptian")).explode("token")
        standalone = (
            egyptian.filter(pl.col("token").is_in(stems.implode()))
            .group_by("token")
            .len(name="standalone")
            .collect(engine="streaming")
        )
        prefixed = (
            pl.concat(
                [
                    egyptian.filter(pl.col("token").str.len_chars() > n + 1).select(
                        token=pl.col("token").str.slice(0, n)
                    )
                    for n in range(1, self.attach_max_len + 1)
                ]
            )
            .filter(pl.col("token").is_in(stems.implode()))
            .group_by("token")
            .len(name="prefixed")
            .collect(engine="streaming")
        )
        table = (
            short.join(franco, left_on="src", right_on="token")
            .with_columns(franco_total=pl.col("franco").sum().over("stem"))
            .join(standalone, left_on="stem", right_on="token", how="left")
            .join(prefixed, left_on="stem", right_on="token", how="left")
            .with_columns(pl.col("standalone", "prefixed").fill_null(0))
            .filter(
                (pl.col("franco_total") >= 20)
                & (pl.col("standalone") < self.attach_ratio * pl.col("franco_total"))
                & (pl.col("prefixed") >= 0.5 * pl.col("franco_total"))
            )
        )
        self.attach = set(table["src"].to_list())
        joined = (
            table.group_by("stem")
            .agg(pl.col("franco").sum())
            .sort("franco", descending=True)
        )
        self.stats["attaching_words"] = len(self.attach)
        logger.info(
            "B0: {} Franco words translate to proclitics that join the next word: {}",
            len(self.attach),
            ", ".join(joined["stem"].head(12).to_list()),
        )

    def _fit_context(
        self, aligned: pl.DataFrame, pairs: pl.DataFrame, per_word: pl.DataFrame
    ) -> None:
        ambiguous = (
            per_word.filter(
                (pl.col("count") >= self.ctx_min_count)
                & (pl.col("best_count") / pl.col("count") <= self.ctx_max_share)
                & pl.col("src").str.contains(r"\p{L}")
                & ~pl.col("src").is_in(list(self.attach))
            )
            .sort("count", descending=True)
            .head(self.ctx_words)
        )
        # Equal token counts do not guarantee alignment: a shifted pair teaches
        # "w" -> "،".  A candidate must be common and spelled like the main
        # translation (بعد / بعض, أكتر / اكتر), which drops such noise.
        candidates = (
            pairs.join(ambiguous.select("src", "best", "count"), on="src")
            .filter(pl.col("len") >= self.ctx_min_share * pl.col("count"))
            .filter(
                pl.struct("tgt", "best").map_elements(
                    lambda r: fuzz.ratio(r["tgt"], r["best"]),
                    return_dtype=pl.Float64,
                )
                >= self.ctx_min_similarity
            )
            .group_by("src", maintain_order=True)
            .head(self.ctx_candidates)
            .filter(pl.len().over("src") >= 2)
            .select("src", "tgt")
        )
        occurrences = (
            aligned.select(
                "src",
                "tgt",
                prev=pl.col("src").list.shift(1),
                next=pl.col("src").list.shift(-1),
            )
            .explode("src", "tgt", "prev", "next")
            .join(candidates, on=["src", "tgt"])
            .with_columns(
                order=pl.int_range(pl.len()).shuffle(seed=self.seed).over("src")
            )
            .filter(pl.col("order") < self.ctx_samples)
        )
        # sorted by the shuffled order, so the held-out tail is a random 10%
        groups = occurrences.sort("src", "order").partition_by("src", as_dict=True)
        kept = tried = 0
        gain = []
        for (word,), rows in tqdm(
            sorted(groups.items()), desc="B0 context classifiers", unit="word"
        ):
            labels = np.asarray(rows["tgt"].to_list(), dtype=object)
            if len(set(labels)) < 2 or len(labels) < 50:
                continue
            tried += 1
            features = self._context_features(
                rows["prev"].to_list(), rows["next"].to_list()
            )
            cut = int(len(labels) * 0.9)
            classifier = LogisticRegression(C=2.0, max_iter=300)
            classifier.fit(features[:cut], labels[:cut])
            held_out = labels[cut:]
            accuracy = float((classifier.predict(features[cut:]) == held_out).mean())
            majority = float((held_out == self.dictionary[word]).mean())
            if accuracy > majority:
                classifier.fit(features, labels)  # refit on every sampled occurrence
                self.classifiers[word] = classifier
                kept += 1
                gain.append(accuracy - majority)
        self.stats.update(
            context_words_tried=tried,
            context_classifiers_kept=kept,
            context_mean_heldout_gain=round(float(np.mean(gain)), 4) if gain else 0.0,
        )
        logger.info(
            "B0+ctx: kept {} of {} classifiers (they beat the majority translation on "
            "held-out occurrences by {:.1%} on average)",
            kept,
            tried,
            self.stats["context_mean_heldout_gain"],
        )

    def _context_features(
        self, prevs: Sequence[str | None], nexts: Sequence[str | None]
    ) -> sp.csr_matrix:
        """[previous word | next word] n-gram vectors, scaled like R3's context block.

        The word's own block of R3 is constant within one word's classifier, so it is
        left out.  A missing neighbour (start or end of the unit) is a zero vector.
        """
        blocks = []
        for words in (prevs, nexts):
            present = [w is not None for w in words]
            matrix = self.featurizer.transform_words([w or "" for w in words])
            mask = sp.diags(np.asarray(present, dtype=np.float32))
            blocks.append(self.featurizer.context_weight * (mask @ matrix))
        return sp.hstack(blocks, format="csr")

    # ---------------------------------------------------------------- inference
    def _nearest(self, words: list[str], chunk: int = 128) -> dict[str, str]:
        result = {}
        pending = [w for w in words if w not in self._nn_cache]
        if pending and self._pool_matrix is not None and self._pool_words:
            matrix = self.featurizer.transform_words(pending).tocsr()
            pool_t = self._pool_matrix.T.tocsc()
            for start in range(0, len(pending), chunk):
                sims = (matrix[start : start + chunk] @ pool_t).tocsr()
                best = np.asarray(sims.argmax(axis=1)).ravel()
                score = np.asarray(sims.max(axis=1).todense()).ravel()
                for i, word in enumerate(pending[start : start + chunk]):
                    self._nn_cache[word] = (
                        self.dictionary[self._pool_words[best[i]]]
                        if score[i] > 0
                        else ""
                    )
        for word in words:
            result[word] = self._nn_cache.get(word, "")
        return result

    def translate_token(self, token: str, neighbours: dict[str, str]) -> str:
        if token in self.dictionary:
            return self.dictionary[token]
        if token.isdigit():
            return token.translate(DIGITS)
        if token in neighbours:
            return neighbours[token]
        return token.translate(PUNCTUATION)

    def translate(
        self, texts: Sequence[str], *, progress: bool = False, desc: str = "B0"
    ) -> list[str]:
        units = [split_units(text) for text in texts]
        unknown = sorted(
            {
                token
                for unit in units
                for _, token in unit
                if token not in self.dictionary
                and not token.isdigit()
                and any(ch.isalpha() for ch in token)
            }
        )
        neighbours = self._nearest(unknown) if unknown else {}
        overrides = self._context_choices(units) if self.use_context else {}
        results = []
        for i, unit in enumerate(
            tqdm(units, desc=desc, unit="unit", disable=not progress, leave=False)
        ):
            out = []
            join_next = False
            for j, (spaced, token) in enumerate(unit):
                if join_next and token == "-" and not spaced:
                    continue  # el-nady -> النادي
                is_word = any(ch.isalpha() for ch in token)
                if join_next and is_word:
                    spaced = False
                choice = overrides.get((i, j)) or self.translate_token(
                    token, neighbours
                )
                if join_next and is_word and out and out[-1][1].endswith("ال"):
                    choice = choice.removeprefix("ال")  # el + الناس -> الناس
                attaches = token in self.attach
                if attaches:
                    choice = choice.rstrip("ـ")  # بـ + كتاب -> بكتاب
                out.append((spaced, choice))
                join_next = (join_next and not is_word) or attaches
            results.append(join_units(out))
        return results

    def _context_choices(
        self, units: list[list[tuple[bool, str]]]
    ) -> dict[tuple[int, int], str]:
        sites: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, unit in enumerate(units):
            for j, (_, token) in enumerate(unit):
                if token in self.classifiers:
                    sites[token].append((i, j))
        choices = {}
        for word, places in sites.items():
            prevs = [units[i][j - 1][1] if j > 0 else None for i, j in places]
            nexts = [
                units[i][j + 1][1] if j + 1 < len(units[i]) else None for i, j in places
            ]
            labels = self.classifiers[word].predict(
                self._context_features(prevs, nexts)
            )
            choices.update(zip(places, labels))
        return choices

    def translate_documents(
        self,
        documents: Sequence[str],
        gap_map: dict[int, int] | None,
        *,
        progress: bool = False,
        desc: str = "B0",
    ) -> list[str]:
        from .training.translator import translate_documents

        return translate_documents(
            self.translate, documents, gap_map, progress=progress, desc=desc
        )

    # -------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cache, self._nn_cache = self._nn_cache, {}
        try:
            joblib.dump(self, path, compress=3)
        finally:
            self._nn_cache = cache

    @staticmethod
    def load(path: str | Path) -> B0Baseline:
        import joblib

        return joblib.load(path)
