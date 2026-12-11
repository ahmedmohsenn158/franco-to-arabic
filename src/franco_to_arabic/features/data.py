"""Segment pairs -> padded id tensors, encoded on the fly (nothing pre-encoded on disk)."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import Dataset, Sampler

from .char_word import CharWordEncoding, CharWordFeaturizer
from .tokenizers import Tokenizer
from .vocab import BOS_ID, EOS_ID, PAD_ID


def load_pairs(
    path: str | Path, source: str = "Franco", target: str = "Egyptian"
) -> tuple[list[str], list[str]]:
    frame = pl.read_parquet(path, columns=[source, target])
    return frame[source].to_list(), frame[target].to_list()


class Seq2SeqDataset(Dataset):
    """`source_encoder` is a tokenizer or a CharWordFeaturizer; targets get <s> ... </s>."""

    def __init__(
        self,
        sources: Sequence[str],
        targets: Sequence[str] | None,
        source_encoder: Tokenizer | CharWordFeaturizer,
        target_tokenizer: Tokenizer | None = None,
        max_target_tokens: int | None = None,
    ) -> None:
        if targets is not None and len(targets) != len(sources):
            raise ValueError("sources and targets differ in length")
        self.sources = sources
        self.targets = targets
        self.source_encoder = source_encoder
        self.target_tokenizer = target_tokenizer
        self.max_target_tokens = max_target_tokens

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        encoded = self.source_encoder.encode(self.sources[index])
        if isinstance(encoded, CharWordEncoding):
            item = {
                "src": encoded.char_ids,
                "src_word": encoded.word_ids,
                "src_bies": encoded.bies_ids,
            }
        else:
            item = {"src": encoded}
        if self.targets is not None and self.target_tokenizer is not None:
            tgt = self.target_tokenizer.encode(self.targets[index])
            if self.max_target_tokens is not None:
                tgt = tgt[: self.max_target_tokens - 2]
            item["tgt"] = [BOS_ID, *tgt, EOS_ID]
        item["index"] = [index]
        return item


def pad(sequences: Sequence[Sequence[int]], value: int = PAD_ID) -> torch.Tensor:
    width = max((len(s) for s in sequences), default=0)
    out = torch.full((len(sequences), max(width, 1)), value, dtype=torch.long)
    for row, seq in enumerate(sequences):
        if seq:
            out[row, : len(seq)] = torch.as_tensor(seq, dtype=torch.long)
    return out


def collate(batch: Sequence[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
    out = {
        key: pad([item[key] for item in batch]) for key in batch[0] if key != "index"
    }
    out["src_lengths"] = torch.tensor([len(item["src"]) for item in batch])
    out["index"] = torch.tensor([item["index"][0] for item in batch])
    return out


class TokenBudgetSampler(Sampler[list[int]]):
    """Batches of similar length whose padded size stays under `max_tokens`.

    Indices are sorted by length inside shuffled pools of `pool_batches` batches,
    which keeps padding small while still mixing the data every epoch.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        max_tokens: int,
        *,
        shuffle: bool = True,
        seed: int = 454,
        pool_size: int = 100_000,
        max_batch_size: int | None = None,
    ) -> None:
        self.lengths = list(lengths)
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.pool_size = pool_size
        self.max_batch_size = max_batch_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        order = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(order)
        batches: list[list[int]] = []
        for start in range(0, len(order), self.pool_size):
            pool = sorted(
                order[start : start + self.pool_size], key=self.lengths.__getitem__
            )
            batch: list[int] = []
            longest = 0
            for index in pool:
                longest_if_added = max(longest, self.lengths[index], 1)
                full = longest_if_added * (len(batch) + 1) > self.max_tokens or (
                    self.max_batch_size is not None
                    and len(batch) >= self.max_batch_size
                )
                if batch and full:
                    batches.append(batch)
                    batch, longest_if_added = [], max(self.lengths[index], 1)
                batch.append(index)
                longest = longest_if_added
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches()) if self.lengths else 0
