"""Label-smoothed cross-entropy that stays small in memory for large vocabularies."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..features.vocab import PAD_ID

# Scores (positions x vocabulary) held at once: 64M float32 values = 256 MB.
MAX_SCORES = 64_000_000


def sequence_loss(
    model,
    batch: dict[str, torch.Tensor],
    *,
    label_smoothing: float = 0.1,
    max_scores: int = MAX_SCORES,
) -> torch.Tensor:
    """Mean loss over the non-padding target tokens.

    With a 50k-word vocabulary, the scores of one batch take up to 2.9 GB, and
    training keeps several copies.  Batches above `max_scores` therefore drop the
    padding and score the rest in chunks; each chunk is recomputed in the backward
    pass instead of being kept.  The loss and gradients are the same either way.
    Character vocabularies stay below the limit and take the direct path.
    """
    hidden = model.hidden(batch)
    target = batch["tgt"][:, 1:]

    def total_loss(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            model.project(h).float(),
            t,
            ignore_index=PAD_ID,
            label_smoothing=label_smoothing,
            reduction="sum",
        )

    count = (target != PAD_ID).sum().clamp(min=1)
    if target.numel() * model.tgt_vocab_size <= max_scores:
        return total_loss(hidden.flatten(0, 1), target.flatten()) / count

    keep = target != PAD_ID
    hidden, target = hidden[keep], target[keep]
    rows = max(1, max_scores // model.tgt_vocab_size)
    total = hidden.new_zeros((), dtype=torch.float32)
    for h, t in zip(hidden.split(rows), target.split(rows)):
        total = total + checkpoint(
            total_loss, h, t, use_reentrant=False, preserve_rng_state=False
        )
    return total / count
