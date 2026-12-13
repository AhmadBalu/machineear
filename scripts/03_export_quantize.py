"""Export TensorFlow Lite variants and score them on cached test conditions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from machineear.data import CONDITIONS, load_condition
from machineear.evaluate import clip_scores, metrics_for, tflite_reconstructor, validation_threshold
from machineear.quantize import export
from machineear.settings import SETTINGS

FULL_CONDITIONS = list(CONDITIONS)
PARTIAL_CONDITIONS = ["native", "p0"]
MODES_ALL = ("fp32", "fp16", "dynamic", "int8")


def load_model(run_dir: Path):
    from machineear.models import build_m0, build_m0c, build_m1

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
    parser.add_argument("--out", type=Path, default=root / "results/raw/exports")
    parser.add_argument("--scores", type=Path, default=root / "results/raw/quant_scores")
    parser.add_argument("--modes", nargs="+", default=list(MODES_ALL))
    args = parser.parse_args()

    # One fixed calibration draw for every run: 256 training patches.
    train_patches, train_index = load_condition("native", "train")
    rng = np.random.default_rng(0)
    indices = rng.choice(len(train_patches), 256, replace=False)
    calibration = np.asarray(train_patches)[indices]
    (root / "results/raw").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "results/raw/calibration_indices.npz", indices=indices)
    args.scores.mkdir(parents=True, exist_ok=True)

    val_patches, val_index = load_condition("native", "validation")
    rows = []
    for run_dir in sorted(args.runs.iterdir()):
        if not (run_dir / "run.json").is_file():
            continue
        model, record = load_model(run_dir)
        modes = MODES_ALL if record["base_model"] == "M1" else ("fp32",)
        if args.modes:
            modes = tuple(m for m in modes if m in args.modes)
        out_dir = args.out / run_dir.name
        sizes = export(model, calibration, out_dir)
        val_scores = clip_scores(tflite_reconstructor((out_dir / "fp32.tflite").read_bytes()),
                                 val_patches, val_index)
        threshold = validation_threshold(val_scores)
        for mode in modes:
            blob = (out_dir / f"{mode}.tflite").read_bytes()
            conditions = FULL_CONDITIONS if mode in ("fp32", "int8") else PARTIAL_CONDITIONS
            reconstruct = tflite_reconstructor(blob)
            for condition in conditions:
                patches, index = load_condition(condition, "test")
                scores = clip_scores(reconstruct, patches, index)
                metrics = metrics_for(scores, threshold)
                rows.append({"run": run_dir.name, "model": record["model"], "mode": mode,
                             "condition": condition, "bytes": sizes[mode], **metrics})
                scores.to_csv(args.scores / f"{run_dir.name}_{mode}_{condition}.csv", index=False)
                print(f"{run_dir.name} {mode} {condition}: pAUC {metrics['pauc']:.4f}", flush=True)
        (out_dir / "run.json").write_text(json.dumps(record, indent=2))
    pd.DataFrame(rows).to_csv(args.scores / "summary.csv", index=False)


if __name__ == "__main__":
    main()
