"""Character-to-word hybrid input features.

The sequence stays at character level (so the character decoder and the CER-friendly
alignment are kept), but every character also carries:

* the id of the word it belongs to, from the source `WordTokenizer` (top-K words,
  otherwise <unk>/▁<unk>), so frequent words get a whole-word embedding; and
* its position inside that word as a BIES tag (Begin, Inside, End, Single).

The space before a word belongs to that word, because the word tokens carry the
space mark; so the three id sequences always have the same length as the text.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tokenizers import CharTokenizer, WordTokenizer, word_pieces
from .vocab import PAD_ID

BIES_TAGS = ("<pad>", "B", "I", "E", "S")
BIES_IDS = {tag: i for i, tag in enumerate(BIES_TAGS)}


def bies_tags(length: int) -> list[int]:
    if length == 1:
        return [BIES_IDS["S"]]
    return [BIES_IDS["B"]] + [BIES_IDS["I"]] * (length - 2) + [BIES_IDS["E"]]


@dataclass(frozen=True)
class CharWordEncoding:
    char_ids: list[int]
    word_ids: list[int]
    bies_ids: list[int]


class CharWordFeaturizer:
    kind = "char_word"
    num_bies = len(BIES_TAGS)

    def __init__(self, chars: CharTokenizer, words: WordTokenizer) -> None:
        self.chars = chars
        self.words = words

    def encode(self, text: str) -> CharWordEncoding:
        word_ids = [PAD_ID] * len(text)
        bies = [PAD_ID] * len(text)
        for start, end, token in word_pieces(text):
            wid = self.words.token_id(token)
            word_ids[start:end] = [wid] * (end - start)
            bies[start:end] = bies_tags(end - start)
        return CharWordEncoding(self.chars.encode(text), word_ids, bies)
