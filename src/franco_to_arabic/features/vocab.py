"""Token <-> id vocabulary with the special tokens shared by every representation."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

PAD, BOS, EOS, UNK = "<pad>", "<s>", "</s>", "<unk>"
SPECIAL_TOKENS: tuple[str, ...] = (PAD, BOS, EOS, UNK)
PAD_ID, BOS_ID, EOS_ID, UNK_ID = range(len(SPECIAL_TOKENS))


@dataclass
class Vocabulary:
    """Ids 0-3 are always <pad>, <s>, </s>, <unk>; extra specials follow them."""

    tokens: list[str]
    counts: dict[str, int] = field(default_factory=dict)
    extra_specials: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if tuple(self.tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError(f"vocabulary must start with {SPECIAL_TOKENS}")
        self._index = {token: i for i, token in enumerate(self.tokens)}
        if len(self._index) != len(self.tokens):
            raise ValueError("vocabulary tokens must be unique")

    @classmethod
    def from_counts(
        cls,
        counts: Mapping[str, int] | Counter,
        *,
        max_size: int | None = None,
        min_freq: int = 1,
        extra_specials: Iterable[str] = (),
    ) -> Vocabulary:
        """Most frequent first; ties broken by the token text so the result is stable."""
        extra = tuple(extra_specials)
        specials = SPECIAL_TOKENS + extra
        ranked = sorted(
            (t for t, c in counts.items() if c >= min_freq and t not in specials),
            key=lambda t: (-counts[t], t),
        )
        if max_size is not None:
            ranked = ranked[: max(0, max_size - len(specials))]
        kept = {t: int(counts[t]) for t in ranked}
        return cls(list(specials) + ranked, kept, extra)

    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(self, token: str) -> bool:
        return token in self._index

    def id(self, token: str, default: int = UNK_ID) -> int:
        return self._index.get(token, default)

    def token(self, index: int) -> str:
        return self.tokens[index]

    @property
    def special_ids(self) -> frozenset[int]:
        return frozenset(range(len(SPECIAL_TOKENS) + len(self.extra_specials)))

    def save(self, path: str | Path) -> None:
        payload = {
            "tokens": self.tokens,
            "counts": self.counts,
            "extra_specials": list(self.extra_specials),
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=0),
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            payload["tokens"],
            {k: int(v) for k, v in payload.get("counts", {}).items()},
            tuple(payload.get("extra_specials", ())),
        )
