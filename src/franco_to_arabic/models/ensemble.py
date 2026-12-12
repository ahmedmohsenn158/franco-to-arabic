"""Several trained models decoded as one by averaging their next-token probabilities."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn


class EnsembleSeq2Seq(nn.Module):
    """Same decoding interface as a single model (encode / init_state / decode_step /
    reorder_state), so greedy and beam search work unchanged.

    At every step each member scores the next token given the same output so far, and
    the scores are the log of the weighted mean of the members' probabilities.  All
    members must read the same source ids and write the same target vocabulary.
    """

    def __init__(
        self, models: Sequence[nn.Module], weights: Sequence[float] | None = None
    ) -> None:
        super().__init__()
        if not models:
            raise ValueError("an ensemble needs at least one model")
        weights = [1.0] * len(models) if weights is None else list(weights)
        if len(weights) != len(models):
            raise ValueError(f"{len(models)} models but {len(weights)} weights")
        if any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("ensemble weights must be positive")
        self.members = nn.ModuleList(models)
        self.log_weights = [math.log(w / sum(weights)) for w in weights]

    def encode(self, batch: dict[str, torch.Tensor]) -> list:
        return [m.encode(batch) for m in self.members]

    def init_state(self, enc: list) -> list:
        return [m.init_state(e) for m, e in zip(self.members, enc)]

    def decode_step(self, prev: torch.Tensor, state: list):
        scores, states = [], []
        for model, log_weight, member_state in zip(
            self.members, self.log_weights, state
        ):
            logits, new_state = model.decode_step(prev, member_state)
            scores.append(torch.log_softmax(logits.float(), dim=-1) + log_weight)
            states.append(new_state)
        return torch.logsumexp(torch.stack(scores), dim=0), states

    def reorder_state(self, state: list, index: torch.Tensor) -> list:
        return [m.reorder_state(s, index) for m, s in zip(self.members, state)]
