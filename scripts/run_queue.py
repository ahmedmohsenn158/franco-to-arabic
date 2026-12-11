"""Train several configs one after another (each in its own process), then summarize.

    python scripts/run_queue.py configs/m1_char.yaml configs/m2_char.yaml ...
    python scripts/run_queue.py --reduced          # the first experiment set
    python scripts/run_queue.py --full             # the remaining runs of the full set

A failed run is reported and the queue moves on.  Re-running the same command
resumes unfinished runs from last.pt and skips runs that already have results.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REDUCED = ["m1_char", "m2_char", "m1_word", "m1_char_word", "m1_char_onehot"]
FULL = ["m1_subword_8k", "m1_subword_2k"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("configs", nargs="*")
    p.add_argument("--reduced", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    configs = list(args.configs)
    if args.reduced:
        configs += [f"configs/{n}.yaml" for n in REDUCED]
    if args.full:
        configs += [f"configs/{n}.yaml" for n in FULL]
    if not configs:
        p.error("give configs, --reduced or --full")

    failed = []
    for config in configs:
        name = Path(config).stem
        if (ROOT / "artifacts" / "runs" / name / "dev_select_metrics.json").exists():
            print(f"=== {name}: already finished, skipping")
            continue
        print(f"=== {name}: starting at {time.strftime('%H:%M')}", flush=True)
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", config]
        for item in args.set:
            cmd += ["--set", item]
        result = subprocess.run(cmd, cwd=ROOT, check=False)
        finished = (
            ROOT / "artifacts" / "runs" / name / "dev_select_metrics.json"
        ).exists()
        if result.returncode != 0 and finished:
            # a crash at interpreter exit after everything was saved (seen on Windows)
            print(f"=== {name}: finished (exit {result.returncode} after saving)")
        elif result.returncode != 0:
            print(f"=== {name}: FAILED (exit {result.returncode})", flush=True)
            failed.append(name)
            if result.returncode in (130, 3221225786):  # Ctrl+C (POSIX, Windows)
                break
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "summarize_runs.py")],
        cwd=ROOT,
        check=False,
    )
    if failed:
        print("failed runs:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
