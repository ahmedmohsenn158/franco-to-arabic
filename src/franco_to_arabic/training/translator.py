"""Inference: units -> model -> text, and whole documents through the test-time path."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence

import torch
from tqdm.auto import tqdm

from ..features.data import Seq2SeqDataset, collate
from ..metrics import evaluate
from ..models.decoding import beam_decode
from ..pipeline import postprocess_document, preprocess_test_source
from ..segment import DEFAULT_MAX_UNIT_CHARS


def autocast_context(device: torch.device, amp: str | None):
    if device.type == "cuda" and amp in ("bf16", "fp16"):
        dtype = torch.bfloat16 if amp == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


class Translator:
    def __init__(
        self,
        model: torch.nn.Module,
        source_encoder,
        target_tokenizer,
        device: torch.device,
        *,
        amp: str | None = "bf16",
        batch_chars: int = 40_000,
        max_batch_size: int = 512,
        cap: int = 1500,
        beam: int = 1,
        length_penalty: float = 1.0,
        max_unit_chars: int = DEFAULT_MAX_UNIT_CHARS,
    ) -> None:
        self.model = model
        self.source_encoder = source_encoder
        self.target_tokenizer = target_tokenizer
        self.device = device
        self.amp = amp
        self.batch_chars = batch_chars
        self.max_batch_size = max_batch_size
        self.cap = cap
        self.beam = max(1, beam)
        self.length_penalty = length_penalty
        self.max_unit_chars = max_unit_chars

    def _batches(self, order: list[int], texts: Sequence[str]) -> list[list[int]]:
        # beam search decodes `beam` hypotheses per text, so fewer texts fit a batch
        budget = self.batch_chars // self.beam
        max_rows = max(1, self.max_batch_size // self.beam)
        batches, batch, longest = [], [], 0
        for i in order:  # longest first
            longest_if_added = max(longest, len(texts[i]))
            if batch and (
                longest_if_added * (len(batch) + 1) > budget or len(batch) >= max_rows
            ):
                batches.append(batch)
                batch, longest_if_added = [], len(texts[i])
            batch.append(i)
            longest = longest_if_added
        if batch:
            batches.append(batch)
        return batches

    @torch.no_grad()
    def translate(
        self, texts: Sequence[str], *, progress: bool = False, desc: str = "decoding"
    ) -> list[str]:
        results = [""] * len(texts)
        order = sorted(
            (i for i, t in enumerate(texts) if t), key=lambda i: -len(texts[i])
        )
        batches = self._batches(order, texts)
        was_training = self.model.training
        self.model.eval()
        try:
            bar = tqdm(
                batches,
                desc=desc,
                unit="batch",
                disable=not progress,
                dynamic_ncols=True,
                leave=False,
            )
            for rows in bar:
                ds = Seq2SeqDataset([texts[i] for i in rows], None, self.source_encoder)
                batch = collate([ds[j] for j in range(len(rows))])
                batch = {
                    k: v.to(self.device, non_blocking=True) for k, v in batch.items()
                }
                with autocast_context(self.device, self.amp):
                    ids = beam_decode(
                        self.model,
                        batch,
                        self.beam,
                        length_penalty=self.length_penalty,
                        cap=self.cap,
                    )
                for i, out in zip(rows, ids):
                    results[i] = self.target_tokenizer.decode(out)
        finally:
            self.model.train(was_training)
        return results

    def translate_documents(
        self,
        documents: Sequence[str],
        gap_map: dict[int, int] | None,
        *,
        progress: bool = False,
        desc: str = "documents",
    ) -> list[str]:
        """Raw Franco documents -> Egyptian documents (the same path as the test set)."""
        return translate_documents(
            self.translate,
            documents,
            gap_map,
            progress=progress,
            desc=desc,
            max_unit_chars=self.max_unit_chars,
        )


def translate_documents(
    translate: Callable[..., list[str]],
    documents: Sequence[str],
    gap_map: dict[int, int] | None,
    *,
    progress: bool = False,
    desc: str = "documents",
    max_unit_chars: int = DEFAULT_MAX_UNIT_CHARS,
) -> list[str]:
    """Normalize and cut each document into units (lines longer than
    `max_unit_chars` are cut into sentences), translate all units at once with
    `translate(units, progress=..., desc=...)`, and reassemble the documents.

    Shared by the neural Translator and the B0 baseline, so every system is scored
    through exactly the path the hidden test set takes.
    """
    plans = [
        preprocess_test_source(doc, max_unit_chars=max_unit_chars)[1]
        for doc in documents
    ]
    units, owners = [], []
    for d, plan in enumerate(plans):
        for unit in plan.flat_units:
            units.append(unit)
            owners.append(d)
    predictions = translate(units, progress=progress, desc=desc)
    per_doc: list[list[str]] = [[] for _ in plans]
    for d, text in zip(owners, predictions):
        per_doc[d].append(text)
    return [
        postprocess_document(plan, preds, gap_map)
        for plan, preds in zip(plans, per_doc)
    ]


def evaluate_documents(
    translator,
    sources: Sequence[str],
    references: Sequence[str],
    gap_map: dict[int, int] | None,
    *,
    progress: bool = False,
    desc: str = "dev",
) -> tuple[dict[str, float], list[str]]:
    predictions = translator.translate_documents(
        sources, gap_map, progress=progress, desc=desc
    )
    return evaluate(predictions, list(references)), predictions
