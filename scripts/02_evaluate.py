"""Score every trained run on all native and noisy test conditions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from machineear.data import CONDITIONS
from machineear.evaluate import evaluate_run
from machineear.models import build_m0, build_m0c, build_m1


def load_model(run_dir: Path):
    record = json.loads((run_dir / "run.json").read_text())
    if record["base_model"] == "M1":
        model = build_m1(channels=record.get("channels", 16), name=record["model"])
    elif record["base_model"] == "M0c":
        model = build_m0c()
    else:
        model = build_m0()
    model.load_weights(run_dir / "best.weights.h5")
    return model, record


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=root / "results/raw/runs")
    parser.add_argument("--out", type=Path, default=root / "results/raw/scores")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    for run_dir in sorted(args.runs.iterdir()):
        if not (run_dir / "run.json").is_file():
            continue
        if args.only and run_dir.name not in args.only:
            continue
        model, record = load_model(run_dir)
        summary = evaluate_run(model, run_dir, args.out, args.conditions)
        print(f"{run_dir.name}: " + ", ".join(
            f"{r.condition} pAUC {r.pauc:.4f}" for r in summary.itertuples()), flush=True)


if __name__ == "__main__":
    main()
