"""YAML experiment configs with `inherit:` and command-line `--set a.b=value` overrides."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a config; `inherit: other.yaml` (relative to this file) is merged first."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("inherit", None)
    if parent:
        data = deep_merge(load_config(path.parent / parent), data)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not key or not _:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        target = data
        *parents, leaf = key.split(".")
        for name in parents:
            target = target.setdefault(name, {})
        target[leaf] = yaml.safe_load(raw)
    return data
