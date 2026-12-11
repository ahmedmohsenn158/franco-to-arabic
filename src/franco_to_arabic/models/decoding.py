"""Batched greedy decoding for any model with encode / init_state / decode_step."""

from __future__ import annotations

import torch

from ..features.vocab import BOS_ID, EOS_ID, PAD_ID


def max_target_steps(src_lengths: torch.Tensor, cap: int) -> torch.Tensor:
    """Longest output allowed per row.

    Measured on train, target/source length ratios are at most 1.05 for long
    segments and 2.2 for segments under 20 characters, so 1.3 x + 20 covers both.
    Token-level targets (words, subwords) are shorter, so the bound is loose for
    them; decoding still stops at </s>.
    """
    return (src_lengths.float() * 1.3 + 20).long().clamp(max=cap)


@torch.no_grad()
def greedy_decode(
    model, batch: dict[str, torch.Tensor], cap: int = 1500
) -> list[list[int]]:
    """Token ids per row, without <s> and </s>.

    Finished rows are removed from the batch as decoding goes on, so a batch costs
    about as much as its longest *output*, not B x the longest.
    """
    enc = model.encode(batch)
    state = model.init_state(enc)
    device = batch["src"].device
    n = batch["src"].size(0)
    limits = max_target_steps(batch["src_lengths"].to(device), cap)
    active = torch.arange(n, device=device)  # original row of each live row
    prev = torch.full((n,), BOS_ID, dtype=torch.long, device=device)
    outputs: list[list[int]] = [[] for _ in range(n)]
    step = 0
    while active.numel():
        logits, state = model.decode_step(prev, state)
        nxt = logits.argmax(dim=-1)
        step += 1
        done = (nxt == EOS_ID) | (nxt == PAD_ID) | (step >= limits[active])
        tokens = nxt.tolist()
        for row, token, finished in zip(active.tolist(), tokens, done.tolist()):
            if token not in (EOS_ID, PAD_ID):
                outputs[row].append(token)
        if bool(done.any()):
            keep = (~done).nonzero(as_tuple=True)[0]
            if keep.numel() == 0:
                break
            state = model.reorder_state(state, keep)
            active, nxt = active[keep], nxt[keep]
        prev = nxt
    return outputs
