"""Checkpoints: full training state (last.pt) and model-only bundles (best.pt)."""

from __future__ import annotations

from pathlib import Path

import torch

from ..features import load_representation
from ..models import build_model


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # never leave a half-written checkpoint behind


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)


def load_for_inference(
    path: str | Path, device: torch.device, features_dir: str | None = None
):
    """(model, source_encoder, target_tokenizer, gap_map, config) from a checkpoint."""
    ckpt = load_checkpoint(path, device)
    config = ckpt["config"]
    root = features_dir or config["data"]["features"]
    source, target = load_representation(config["representation"], root)
    model = build_model(config["model"], source, target)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, source, target, ckpt.get("gap_map"), config
