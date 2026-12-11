"""Leakage-safe, document-level train/dev splitting.

Documents whose normalized Franco text is identical (lowercase + collapsed
whitespace, the EDA's diagnostic key) form one group and always land in the
same split.
"""

from __future__ import annotations

import hashlib
import re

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

    A key's split depends only on the key and the seed (a hash of both mapped
    to [0, 1)), never on the other keys. So adding, removing or changing
    documents elsewhere never moves a group to another split, and dev scores
    stay comparable across preprocessing runs. Split sizes match the fractions
    up to sampling noise.
    """
    return {
        key: _split_for_position(
            _hash_position(key, seed), dev_final_fraction, dev_select_fraction
        )
        for key in set(group_keys)
    }


def _hash_position(key: str, seed: int) -> float:
    """A uniform number in [0, 1) derived from the key and the seed."""
    digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def _split_for_position(
    position: float, dev_final_fraction: float, dev_select_fraction: float
) -> str:
    if position < dev_final_fraction:
        return "dev_final"
    if position < dev_final_fraction + dev_select_fraction:
        return "dev_select"
    return "train"
