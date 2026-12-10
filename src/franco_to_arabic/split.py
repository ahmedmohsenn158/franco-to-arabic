"""Leakage-safe, document-level train/dev splitting.

Documents whose normalized Franco text is identical (lowercase + collapsed
whitespace, the EDA's diagnostic key) form one group and always land in the
same split.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

_WHITESPACE_RE = re.compile(r"\s+")

SPLIT_NAMES = ("train", "dev_select", "dev_final")
DEV_SPLIT_NAMES = ("dev_select", "dev_final")
DEFAULT_SEED = 454
DEFAULT_DEV_FRACTION = 0.02


def group_key(franco: str) -> str:
    """Stable 16-hex-digit key for the normalized Franco document."""
    normalized = _WHITESPACE_RE.sub(" ", franco.lower()).strip()
    return hashlib.blake2b(normalized.encode("utf-8"), digest_size=8).hexdigest()


def assign_splits(
    group_keys: list[str],
    dev_select_fraction: float = DEFAULT_DEV_FRACTION,
    dev_final_fraction: float = DEFAULT_DEV_FRACTION,
    seed: int = DEFAULT_SEED,
) -> dict[str, str]:
    """Map each unique group key to a split name, deterministically.

    Groups are shuffled with ``seed``; the first ones go to dev_final, the next
    ones to dev_select and the rest to train.
    """
    unique = sorted(set(group_keys))
    order = np.random.default_rng(seed).permutation(len(unique))
    n_final = round(len(unique) * dev_final_fraction)
    n_select = round(len(unique) * dev_select_fraction)
    assignment: dict[str, str] = {}
    for rank, index in enumerate(order):
        assignment[unique[index]] = _split_for_rank(rank, n_final, n_select)
    return assignment


def _split_for_rank(rank: int, n_final: int, n_select: int) -> str:
    if rank < n_final:
        return "dev_final"
    if rank < n_final + n_select:
        return "dev_select"
    return "train"
