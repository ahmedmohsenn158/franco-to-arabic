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


def _length_penalty(lengths: torch.Tensor, alpha: float) -> torch.Tensor:
    """GNMT length penalty ((5 + len) / 6) ** alpha; alpha 0 = raw log-probability."""
    return ((5.0 + lengths.float()) / 6.0) ** alpha


@torch.no_grad()
def beam_decode(
    model,
    batch: dict[str, torch.Tensor],
    beam: int = 5,
    *,
    length_penalty: float = 1.0,
    cap: int = 1500,
) -> list[list[int]]:
    """Batched beam search; token ids per row, without <s> and </s>.

    Every row keeps `beam` hypotheses.  A hypothesis that has produced </s> is
    frozen (it may only repeat </s> at no cost), and a row is done when all its
    hypotheses are frozen or it reaches its length limit.  Done rows leave the batch,
    as in greedy decoding.  The winner maximizes log-probability / length penalty,
    where the length counts the closing </s>.  beam=1 is greedy decoding.
    """
    if beam <= 1:
        return greedy_decode(model, batch, cap=cap)
    device = batch["src"].device
    n, k = batch["src"].size(0), beam
    limits = max_target_steps(batch["src_lengths"].to(device), cap)
    state = model.init_state(model.encode(batch))
    state = model.reorder_state(
        state, torch.arange(n, device=device).repeat_interleave(k)
    )

    rows = torch.arange(n, device=device)  # original row of each live group
    scores = torch.full((n, k), float("-inf"), device=device)
    scores[:, 0] = 0.0  # all beams start identical: expand only the first
    finished = torch.zeros(n, k, dtype=torch.bool, device=device)
    lengths = torch.zeros(n, k, dtype=torch.long, device=device)
    tokens = torch.empty(n * k, 0, dtype=torch.long, device=device)
    prev = torch.full((n * k,), BOS_ID, dtype=torch.long, device=device)
    outputs: list[list[int]] = [[] for _ in range(n)]
    step = 0
    while rows.numel():
        logits, state = model.decode_step(prev, state)
        logp = torch.log_softmax(logits.float(), dim=-1)
        vocab = logp.size(-1)
        logp[:, PAD_ID] = float("-inf")
        logp[:, BOS_ID] = float("-inf")
        g = rows.numel()
        logp = logp.view(g, k, vocab)
        frozen = torch.full((vocab,), float("-inf"), device=device)
        frozen[EOS_ID] = 0.0
        logp = torch.where(finished[..., None], frozen, logp)

        top, index = (scores[..., None] + logp).view(g, k * vocab).topk(k, dim=-1)
        origin = torch.div(index, vocab, rounding_mode="floor")  # (g, k)
        token = index % vocab
        flat = (torch.arange(g, device=device)[:, None] * k + origin).view(-1)

        was_finished = finished.gather(1, origin)
        finished = was_finished | (token == EOS_ID)
        lengths = lengths.gather(1, origin) + (~was_finished).long()
        scores = top
        tokens = torch.cat([tokens[flat], token.view(-1, 1)], dim=1)
        state = model.reorder_state(state, flat)
        step += 1

        done = finished.all(dim=1) | (step >= limits[rows])
        if bool(done.any()):
            normalized = scores / _length_penalty(lengths, length_penalty)
            best = normalized.argmax(dim=1)
            for group in done.nonzero(as_tuple=True)[0].tolist():
                b = int(best[group])
                seq = tokens[group * k + b, : int(lengths[group, b])].tolist()
                outputs[int(rows[group])] = [
                    t for t in seq if t not in (EOS_ID, PAD_ID, BOS_ID)
                ]
            keep = (~done).nonzero(as_tuple=True)[0]
            if keep.numel() == 0:
                break
            beams = (keep[:, None] * k + torch.arange(k, device=device)).view(-1)
            state = model.reorder_state(state, beams)
            rows, scores, finished, lengths = (
                rows[keep],
                scores[keep],
                finished[keep],
                lengths[keep],
            )
            tokens, token = tokens[beams], token[keep]
        prev = token.view(-1)
    return outputs
