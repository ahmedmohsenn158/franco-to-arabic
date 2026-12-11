"""Source-side input representation shared by both models (R1, R2, R4, R5, R6)."""

from __future__ import annotations

import torch
from torch import nn

from ..features.embeddings import CharWordEmbedding, OneHotEmbedding
from ..features.vocab import PAD_ID


class SourceEmbedding(nn.Module):
    """batch -> (B, S, out_dim).

    kind:
        onehot     fixed one-hot vectors (R1); out_dim = vocab size unless
                   `project_to` is given (a bias-free linear map, needed by M2)
        trainable  learned nn.Embedding (R2 characters, R4 words, R5 subwords)
        char_word  character + containing word + BIES embeddings (R6)
    """

    def __init__(
        self,
        kind: str,
        vocab_size: int,
        dim: int,
        *,
        num_words: int | None = None,
        num_bies: int | None = None,
        project_to: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.project: nn.Module | None = None
        if kind == "onehot":
            self.embed = OneHotEmbedding(vocab_size)
            out_dim = vocab_size
            if project_to is not None and project_to != vocab_size:
                self.project = nn.Linear(vocab_size, project_to, bias=False)
                out_dim = project_to
        elif kind == "trainable":
            self.embed = nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
            nn.init.normal_(self.embed.weight, std=dim**-0.5)
            with torch.no_grad():
                self.embed.weight[PAD_ID].zero_()
            out_dim = dim
        elif kind == "char_word":
            if num_words is None or num_bies is None:
                raise ValueError("char_word needs num_words and num_bies")
            self.embed = CharWordEmbedding(
                vocab_size,
                num_words,
                num_bies,
                out_dim=dim,
                char_dim=dim // 2,
                word_dim=dim // 2,
                dropout=dropout,
            )
            out_dim = dim
        else:
            raise ValueError(f"unknown source embedding kind {kind!r}")
        self.out_dim = out_dim

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.kind == "char_word":
            return self.embed(batch["src"], batch["src_word"], batch["src_bies"])
        x = self.embed(batch["src"])
        return self.project(x) if self.project is not None else x
