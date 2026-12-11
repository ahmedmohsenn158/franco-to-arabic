"""Table of every finished run's dev_select scores (artifacts/runs/*/dev_select_metrics.json).

python scripts/summarize_runs.py            # prints markdown, writes artifacts/runs/summary.md
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runs = ROOT / "artifacts" / "runs"
    rows = []
    for metrics_path in sorted(runs.glob("*/dev_select_metrics.json")):
        run = metrics_path.parent
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        steps = ""
        history = run / "metrics.jsonl"
        if history.exists():
            lines = history.read_text(encoding="utf-8").strip().splitlines()
            steps = f"{json.loads(lines[-1])['step']:,}" if lines else ""
        rows.append((metrics["cer"], run.name, config, metrics, steps))
    lines = [
        "| Run | Model | Representation | Embedding | Steps | dev_select CER | WER | Exact match |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for cer, name, config, metrics, steps in sorted(rows, key=lambda r: r[0]):
        model = config["model"]
        lines.append(
            f"| {name} | {model['type']} | {config['representation']} "
            f"| {model.get('embedding', 'trainable')} | {steps} | {cer:.4f} "
            f"| {metrics['wer']:.4f} | {metrics['exact_match']:.3f} |"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "summary.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
