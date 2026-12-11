"""M1: BiLSTM encoder + two-layer LSTM decoder with attention.

Decoder per target step t (no input feeding, so training runs each LSTM over the
whole target in one cuDNN call):

    a_t   = LSTM_A(embed(y_{t-1}))                 first decoder layer
    c_t   = attention(a_t, encoder states)         Luong "general" score
    b_t   = LSTM_B([a_t ; c_t])                    second layer sees the context
    logit = W_out tanh(W_c [b_t ; c_t])

cuDNN LSTMs are not autocast to bf16, so their inputs and states are cast to the
weights' dtype (float32; TF32 tensor cores still apply).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..features.vocab import PAD_ID
from .embedding import SourceEmbedding


def _run_lstm(lstm: nn.LSTM, x: torch.Tensor, state=None):
    dtype = lstm.weight_ih_l0.dtype
    if state is not None:
        state = tuple(s.to(dtype).contiguous() for s in state)
    return lstm(x.to(dtype), state)


class LSTMSeq2Seq(nn.Module):
    def __init__(
        self,
        src_embedding: SourceEmbedding,
        tgt_vocab_size: int,
        *,
        tgt_emb_dim: int = 256,
        enc_hidden: int = 512,
        enc_layers: int = 3,
        dec_hidden: int = 1024,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.tgt_vocab_size = tgt_vocab_size
        self.src_embed = src_embedding
        self.encoder = nn.LSTM(
            src_embedding.out_dim,
            enc_hidden,
            enc_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if enc_layers > 1 else 0.0,
        )
        mem = 2 * enc_hidden
        self.bridge = nn.Linear(mem, dec_hidden)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, tgt_emb_dim, padding_idx=PAD_ID)
        self.dec_a = nn.LSTM(tgt_emb_dim, dec_hidden, batch_first=True)
        self.attn = nn.Linear(dec_hidden, mem, bias=False)
        self.dec_b = nn.LSTM(dec_hidden + mem, dec_hidden, batch_first=True)
        self.combine = nn.Linear(dec_hidden + mem, dec_hidden)
        self.out = nn.Linear(dec_hidden, tgt_vocab_size)
        self.drop = nn.Dropout(dropout)

    # ------------------------------------------------------------------ encoder
    def encode(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self.drop(self.src_embed(batch))
        lengths = batch["src_lengths"].clamp(min=1).cpu()
        packed = pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        out, (h, _) = _run_lstm(self.encoder, packed)
        memory, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        final = torch.cat([h[-2], h[-1]], dim=-1)  # top layer, both directions
        h0 = torch.tanh(self.bridge(final)).unsqueeze(0)
        return {"memory": self.drop(memory), "mask": batch["src"] != PAD_ID, "h0": h0}

    def _attend(self, query, memory, mask):
        scores = torch.bmm(self.attn(query), memory.transpose(1, 2).to(query.dtype))
        scores = scores.float().masked_fill(~mask[:, None, :], float("-inf"))
        weights = scores.softmax(dim=-1)
        return torch.bmm(weights.to(memory.dtype), memory)

    def _combine(self, b, ctx):
        return self.drop(
            torch.tanh(self.combine(torch.cat([b, ctx.to(b.dtype)], dim=-1)))
        )

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """Output-layer inputs -> one score per target vocabulary entry."""
        return self.out(hidden)

    # ----------------------------------------------------------------- training
    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.project(self.hidden(batch))

    def hidden(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Inputs of the output layer, (B, T, dec_hidden); see training/loss.py."""
        enc = self.encode(batch)
        h0 = enc["h0"]
        state = (h0, torch.zeros_like(h0))
        y = self.drop(self.tgt_embed(batch["tgt"][:, :-1]))
        a, _ = _run_lstm(self.dec_a, y, state)
        ctx = self._attend(a, enc["memory"], enc["mask"])
        b_in = self.drop(torch.cat([a, ctx.to(a.dtype)], dim=-1))
        b, _ = _run_lstm(self.dec_b, b_in, state)
        return self._combine(b, ctx)

    # ---------------------------------------------------------------- inference
    def init_state(self, enc: dict[str, torch.Tensor]) -> dict:
        h0 = enc["h0"]
        zeros = torch.zeros_like(h0)
        return {
            "a": (h0, zeros),
            "b": (h0, zeros),
            "memory": enc["memory"],
            "mask": enc["mask"],
        }

    def decode_step(self, prev: torch.Tensor, state: dict):
        y = self.tgt_embed(prev).unsqueeze(1)
        a, state_a = _run_lstm(self.dec_a, y, state["a"])
        ctx = self._attend(a, state["memory"], state["mask"])
        b, state_b = _run_lstm(
            self.dec_b, torch.cat([a, ctx.to(a.dtype)], -1), state["b"]
        )
        logits = self.project(self._combine(b, ctx))[:, 0]
        return logits, {**state, "a": state_a, "b": state_b}

    @staticmethod
    def reorder_state(state: dict, index: torch.Tensor) -> dict:
        return {
            "a": tuple(s.index_select(1, index) for s in state["a"]),
            "b": tuple(s.index_select(1, index) for s in state["b"]),
            "memory": state["memory"].index_select(0, index),
            "mask": state["mask"].index_select(0, index),
        }
