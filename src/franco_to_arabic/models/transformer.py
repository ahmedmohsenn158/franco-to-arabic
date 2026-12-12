"""M2: pre-LayerNorm Transformer encoder-decoder with a KV cache for decoding.

Attention uses F.scaled_dot_product_attention (flash / memory-efficient kernels).
Sinusoidal positions are added to the token embeddings and normalized with a
LayerNorm.  Target embeddings are tied to the output.

Source vectors must be about as large as the positions (rms 0.71) before the two are
added.  Trainable and one-hot inputs start at rms 0.03-0.04, which nearly hides the
characters; `scale_source` multiplies them by sqrt(dim), as the target side always
does.  Char+word inputs already start at about 0.6 and are not scaled.  The option
is off by default so that checkpoints trained without it keep working.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..features.vocab import PAD_ID
from .embedding import SourceEmbedding


def sinusoidal_positions(max_len: int, dim: int) -> torch.Tensor:
    position = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    table = torch.zeros(max_len, dim)
    table[:, 0::2] = torch.sin(position * div)
    table[:, 1::2] = torch.cos(position * div)
    return table


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)
        self.dropout = dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        return x.view(b, t, self.heads, d // self.heads).transpose(1, 2)

    def keys_values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(x).chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def forward(self, x, k, v, mask=None, causal=False) -> torch.Tensor:
        q = self._split(self.q(x))
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        b, h, t, dh = out.shape
        return self.o(out.transpose(1, 2).reshape(b, t, h * dh))


class FeedForward(nn.Sequential):
    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )


class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, ffn, dropout) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout)
        self.ffn = FeedForward(dim, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, *self.attn.keys_values(h), mask=mask))
        return x + self.drop(self.ffn(self.ln2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, dim, heads, ffn, dropout) -> None:
        super().__init__()
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(dim) for _ in range(3))
        self.self_attn = Attention(dim, heads, dropout)
        self.cross_attn = Attention(dim, heads, dropout)
        self.ffn = FeedForward(dim, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem_k, mem_v, mem_mask, cache: dict | None = None):
        h = self.ln1(x)
        k, v = self.self_attn.keys_values(h)
        if cache is None:  # training: whole target at once
            x = x + self.drop(self.self_attn(h, k, v, causal=True))
        else:  # decoding: one new position, attend to everything so far
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
            x = x + self.self_attn(h, k, v)
        x = x + self.drop(self.cross_attn(self.ln2(x), mem_k, mem_v, mask=mem_mask))
        return x + self.drop(self.ffn(self.ln3(x)))


class TransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        src_embedding: SourceEmbedding,
        tgt_vocab_size: int,
        *,
        dim: int = 512,
        heads: int = 8,
        ffn: int = 2048,
        enc_layers: int = 6,
        dec_layers: int = 6,
        dropout: float = 0.1,
        max_len: int = 2048,
        scale_source: bool = False,
    ) -> None:
        super().__init__()
        if src_embedding.out_dim != dim:
            raise ValueError("the source embedding must produce `dim` features")
        self.dim = dim
        self.tgt_vocab_size = tgt_vocab_size
        self.src_embed = src_embedding
        scaled = scale_source and src_embedding.kind != "char_word"
        self.src_scale = math.sqrt(dim) if scaled else 1.0
        self.tgt_embed = nn.Embedding(tgt_vocab_size, dim, padding_idx=PAD_ID)
        nn.init.normal_(self.tgt_embed.weight, std=dim**-0.5)
        self.register_buffer(
            "positions", sinusoidal_positions(max_len, dim), persistent=False
        )
        self.src_ln, self.tgt_ln = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.encoder = nn.ModuleList(
            EncoderLayer(dim, heads, ffn, dropout) for _ in range(enc_layers)
        )
        self.decoder = nn.ModuleList(
            DecoderLayer(dim, heads, ffn, dropout) for _ in range(dec_layers)
        )
        self.enc_norm, self.dec_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.out_bias = nn.Parameter(torch.zeros(tgt_vocab_size))
        self.drop = nn.Dropout(dropout)
        self.max_len = max_len

    def _embed_target(self, tokens: torch.Tensor, offset: int = 0) -> torch.Tensor:
        pos = self.positions[offset : offset + tokens.size(1)]
        x = self.tgt_embed(tokens) * math.sqrt(self.dim) + pos
        return self.drop(self.tgt_ln(x))

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """Output-layer inputs -> one score per target vocabulary entry."""
        return F.linear(hidden, self.tgt_embed.weight, self.out_bias)

    def encode(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        src = self.src_embed(batch) * self.src_scale
        x = self.drop(self.src_ln(src + self.positions[: src.size(1)]))
        keep = batch["src"] != PAD_ID
        mask = keep[:, None, None, :]  # (B, 1, 1, S): True = attend
        for layer in self.encoder:
            x = layer(x, mask)
        return {"memory": self.enc_norm(x), "mask": mask}

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.project(self.hidden(batch))

    def hidden(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Inputs of the output layer, (B, T, dim); see training/loss.py."""
        enc = self.encode(batch)
        x = self._embed_target(batch["tgt"][:, :-1])
        for layer in self.decoder:
            k, v = layer.cross_attn.keys_values(enc["memory"])
            x = layer(x, k, v, enc["mask"])
        return self.dec_norm(x)

    # ---------------------------------------------------------------- inference
    def init_state(self, enc: dict[str, torch.Tensor]) -> dict:
        cross = [layer.cross_attn.keys_values(enc["memory"]) for layer in self.decoder]
        return {
            "pos": 0,
            "cache": [{} for _ in self.decoder],
            "cross": cross,
            "mask": enc["mask"],
        }

    def decode_step(self, prev: torch.Tensor, state: dict):
        x = self._embed_target(prev[:, None], offset=state["pos"])
        for layer, cache, (k, v) in zip(self.decoder, state["cache"], state["cross"]):
            x = layer(x, k, v, state["mask"], cache=cache)
        state["pos"] += 1
        return self.project(self.dec_norm(x))[:, 0], state

    @staticmethod
    def reorder_state(state: dict, index: torch.Tensor) -> dict:
        return {
            "pos": state["pos"],
            "cache": [
                {k: t.index_select(0, index) for k, t in c.items()}
                for c in state["cache"]
            ],
            "cross": [
                (k.index_select(0, index), v.index_select(0, index))
                for k, v in state["cross"]
            ],
            "mask": state["mask"].index_select(0, index),
        }
