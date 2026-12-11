"""Input embeddings: fixed one-hot vs trainable, and the char-to-word hybrid."""

from __future__ import annotations

import torch
from torch import nn

from .vocab import PAD_ID


class OneHotEmbedding(nn.Module):
    """Fixed one-hot vectors (no trainable parameters); <pad> maps to all zeros."""

    def __init__(self, vocab_size: int, padding_idx: int = PAD_ID) -> None:
        super().__init__()
        weight = torch.eye(vocab_size)
        weight[padding_idx] = 0
        self.register_buffer("weight", weight, persistent=False)
        self.embedding_dim = vocab_size

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(ids, self.weight)


def make_embedding(kind: str, vocab_size: int, dim: int | None = None) -> nn.Module:
    """kind: "onehot" (dim = vocab size, frozen) or "trainable" (learned, dim given)."""
    if kind == "onehot":
        return OneHotEmbedding(vocab_size)
    if kind == "trainable":
        if dim is None:
            raise ValueError("trainable embeddings need a dimension")
        return nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
    raise ValueError(f"unknown embedding kind {kind!r}")


def embedding_dim(module: nn.Module) -> int:
    return module.embedding_dim


class CharWordEmbedding(nn.Module):
    """[char emb ; word emb of the containing word ; BIES emb] -> Linear -> out_dim."""

    def __init__(
        self,
        num_chars: int,
        num_words: int,
        num_bies: int,
        out_dim: int,
        char_dim: int = 128,
        word_dim: int = 128,
        bies_dim: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.chars = nn.Embedding(num_chars, char_dim, padding_idx=PAD_ID)
        self.words = nn.Embedding(num_words, word_dim, padding_idx=PAD_ID)
        self.bies = nn.Embedding(num_bies, bies_dim, padding_idx=PAD_ID)
        self.project = nn.Linear(char_dim + word_dim + bies_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.embedding_dim = out_dim

    def forward(
        self, char_ids: torch.Tensor, word_ids: torch.Tensor, bies_ids: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat(
            [self.chars(char_ids), self.words(word_ids), self.bies(bies_ids)], -1
        )
        return self.dropout(self.project(x))
