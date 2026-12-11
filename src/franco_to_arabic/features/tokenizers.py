"""Reversible tokenizers for the three sequence granularities: character, word, subword.

All tokenizers share the special ids of `vocab.SPECIAL_TOKENS` (pad 0, bos 1, eos 2,
unk 3), so a model can swap representations without changing its embedding code.
`encode` never adds <s>/</s>; the dataset does that.

Round trip: decode(encode(text)) == text for every text whose tokens are all known
and which has no double spaces or spaces at its edges (the cleaned segments never do).
"""

from __future__ import annotations

import io
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol

import regex

from .vocab import BOS_ID, EOS_ID, PAD_ID, UNK, UNK_ID, Vocabulary

SPACE_MARK = "▁"  # "▁", the SentencePiece word-start mark
WORD_CHARS = r"\p{L}\p{M}\p{N}_'"
# A word is a run of letters/marks/digits/_/' (so 3'shan, الـ and vocalized words stay
# whole); every other non-space character is a token of its own.  The optional leading
# space is folded into the token as SPACE_MARK.  The same pattern is used by polars
# (Rust regex) in scripts/build_features.py to count the corpus quickly.
WORD_TOKEN_PATTERN = rf" ?(?:[{WORD_CHARS}]+|[^\s{WORD_CHARS}])"
_WORD_TOKEN_RE = regex.compile(WORD_TOKEN_PATTERN)
UNK_SPACED = SPACE_MARK + UNK


class Tokenizer(Protocol):
    kind: str

    def __len__(self) -> int: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Iterable[int]) -> str: ...
    def save(self, directory: str | Path) -> None: ...


def _write_meta(directory: Path, meta: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tokenizer.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",  # same bytes on Windows, so rebuilt artifacts match git
    )


def _strip_specials(ids: Iterable[int]) -> Iterator[int]:
    """Drop <pad>/<s>, stop at </s>."""
    for i in ids:
        i = int(i)
        if i == EOS_ID:
            return
        if i in (PAD_ID, BOS_ID):
            continue
        yield i


# --------------------------------------------------------------------------- char


class CharTokenizer:
    """One id per Unicode code point; the space is an ordinary symbol."""

    kind = "char"

    def __init__(self, vocab: Vocabulary, unk_text: str = "") -> None:
        self.vocab = vocab
        self.unk_text = unk_text

    @classmethod
    def from_counts(cls, counts: Counter, *, min_freq: int = 1) -> CharTokenizer:
        return cls(Vocabulary.from_counts(counts, min_freq=min_freq))

    @classmethod
    def fit(cls, texts: Iterable[str], *, min_freq: int = 1) -> CharTokenizer:
        counts: Counter = Counter()
        for text in texts:
            counts.update(text)
        return cls.from_counts(counts, min_freq=min_freq)

    def __len__(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        return [self.vocab.id(ch) for ch in text]

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in _strip_specials(ids):
            out.append(self.unk_text if i == UNK_ID else self.vocab.token(i))
        return "".join(out)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        _write_meta(directory, {"kind": self.kind})
        self.vocab.save(directory / "vocab.json")

    @classmethod
    def load(cls, directory: str | Path) -> CharTokenizer:
        return cls(Vocabulary.load(Path(directory) / "vocab.json"))


# --------------------------------------------------------------------------- word


def word_pieces(text: str) -> list[tuple[int, int, str]]:
    """(start, end, token) spans that tile `text` exactly when it is single-spaced.

    The first token gets SPACE_MARK too (as if the text began with a space), so a word
    has the same form at the start of a segment and in its middle.
    """
    pieces = []
    for m in _WORD_TOKEN_RE.finditer(" " + text):
        start, end = m.span()
        token = m.group()
        if token[0] == " ":
            token = SPACE_MARK + token[1:]
        pieces.append((max(start - 1, 0), end - 1, token))
    return pieces


def word_tokens(text: str) -> list[str]:
    return [token for _, _, token in word_pieces(text)]


class WordTokenizer:
    """Top-K word/punctuation vocabulary; anything else becomes <unk> or ▁<unk>.

    Keeping the space mark on the unknown token preserves the spacing on decode, so
    an unknown word costs only its own characters in CER, not the surrounding space.
    """

    kind = "word"

    def __init__(self, vocab: Vocabulary, unk_text: str = "") -> None:
        self.vocab = vocab
        self.unk_text = unk_text
        self._unk_spaced_id = vocab.id(UNK_SPACED)

    @classmethod
    def from_counts(
        cls, counts: Counter, *, max_size: int | None = None, min_freq: int = 1
    ) -> WordTokenizer:
        vocab = Vocabulary.from_counts(
            counts, max_size=max_size, min_freq=min_freq, extra_specials=(UNK_SPACED,)
        )
        return cls(vocab)

    @classmethod
    def fit(
        cls, texts: Iterable[str], *, max_size: int | None = None, min_freq: int = 1
    ) -> WordTokenizer:
        counts: Counter = Counter()
        for text in texts:
            counts.update(word_tokens(text))
        return cls.from_counts(counts, max_size=max_size, min_freq=min_freq)

    def __len__(self) -> int:
        return len(self.vocab)

    def token_id(self, token: str) -> int:
        index = self.vocab.id(token, -1)
        if index >= 0:
            return index
        return self._unk_spaced_id if token[0] == SPACE_MARK else UNK_ID

    def encode(self, text: str) -> list[int]:
        return [self.token_id(token) for token in word_tokens(text)]

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in _strip_specials(ids):
            if i == UNK_ID:
                out.append(self.unk_text)
            elif i == self._unk_spaced_id:
                out.append(" " + self.unk_text)
            else:
                out.append(self.vocab.token(i).replace(SPACE_MARK, " "))
        text = "".join(out)
        return text.removeprefix(" ")

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        _write_meta(directory, {"kind": self.kind, "pattern": WORD_TOKEN_PATTERN})
        self.vocab.save(directory / "vocab.json")

    @classmethod
    def load(cls, directory: str | Path) -> WordTokenizer:
        return cls(Vocabulary.load(Path(directory) / "vocab.json"))


# ------------------------------------------------------------------------ subword


SENTENCEPIECE_OPTIONS = {
    "model_type": "bpe",
    "character_coverage": 1.0,  # every training character gets its own piece
    "normalization_rule_name": "identity",  # no NFKC: the target is scored raw
    "add_dummy_prefix": True,
    "remove_extra_whitespaces": False,
    "split_digits": True,  # target only; see SOURCE_SENTENCEPIECE_OPTIONS
    "byte_fallback": True,  # unseen test characters still decode exactly
    "unk_surface": "",
    "pad_id": PAD_ID,
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
    "unk_id": UNK_ID,
    "max_sentence_length": 8192,
    "shuffle_input_sentence": False,  # the caller samples with a fixed seed
    "num_threads": 8,
    "minloglevel": 2,
}


# In Franco, digits are letters (3 = ع, 7 = ح, 2 = ء, 5 = خ), so they must be able
# to merge with the letters around them: "3shan" -> "▁3shan", not "▁", "3", "shan".
# split_by_number=False lets a digit merge with a following letter ("3" + "shan").
SOURCE_SENTENCEPIECE_OPTIONS = {"split_digits": False, "split_by_number": False}


class SubwordTokenizer:
    """SentencePiece BPE trained from scratch on the training segments only."""

    kind = "subword"

    def __init__(self, model_proto: bytes) -> None:
        import sentencepiece as spm

        self.model_proto = model_proto
        self.processor = spm.SentencePieceProcessor(model_proto=model_proto)

    @classmethod
    def fit(
        cls, texts: Iterable[str], *, vocab_size: int, **options
    ) -> SubwordTokenizer:
        import sentencepiece as spm

        writer = io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(texts),
            model_writer=writer,
            vocab_size=vocab_size,
            **(SENTENCEPIECE_OPTIONS | options),
        )
        return cls(writer.getvalue())

    def __getstate__(self) -> dict:  # the C++ processor itself is not picklable
        return {"model_proto": self.model_proto}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["model_proto"])

    def __len__(self) -> int:
        return self.processor.get_piece_size()

    def encode(self, text: str) -> list[int]:
        return self.processor.encode(text)

    def pieces(self, text: str) -> list[str]:
        return self.processor.encode(text, out_type=str)

    def decode(self, ids: Iterable[int]) -> str:
        return self.processor.decode(list(_strip_specials(ids)))

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        _write_meta(directory, {"kind": self.kind, "vocab_size": len(self)})
        (directory / "spm.model").write_bytes(self.model_proto)

    @classmethod
    def load(cls, directory: str | Path) -> SubwordTokenizer:
        return cls((Path(directory) / "spm.model").read_bytes())


TOKENIZER_TYPES = {
    CharTokenizer.kind: CharTokenizer,
    WordTokenizer.kind: WordTokenizer,
    SubwordTokenizer.kind: SubwordTokenizer,
}


def load_tokenizer(
    directory: str | Path,
) -> CharTokenizer | WordTokenizer | SubwordTokenizer:
    meta = json.loads((Path(directory) / "tokenizer.json").read_text(encoding="utf-8"))
    return TOKENIZER_TYPES[meta["kind"]].load(directory)
