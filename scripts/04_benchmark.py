"""Benchmark CPU latency and memory of every exported flatbuffer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from machineear.audio import FAN_ROOT
from machineear.benchmark import end_to_end_ms, invoke_ms, peak_rss_mb
from machineear.data import load_condition
from machineear.settings import SETTINGS

PATCH = np.zeros((1, 5, 128, 1), dtype=np.float32)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=root / "results/raw/exports")
    parser.add_argument("--out", type=Path, default=root / "results/raw/latency")
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--clips", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    patches, index = load_condition("native", "test")
    example = np.asarray(patches[int(index.iloc[0]["start"]):int(index.iloc[0]["start"]) + 1])[..., None]
    from machineear.paths import OUTPUT_ROOT
    scaler = OUTPUT_ROOT / SETTINGS["scaler"]["file"]
    split = pd.read_csv(OUTPUT_ROOT / SETTINGS["split"]["manifest"], keep_default_na=False)
    wavs = [FAN_ROOT / p for p in split.query("split == 'test'")["path"].head(args.clips)]

    rows = []
    for export_dir in sorted(args.exports.iterdir()):
        if not (export_dir / "sizes.json").is_file():
            continue
        sizes = json.loads((export_dir / "sizes.json").read_text())
        for blob_path in sorted(export_dir.glob("*.tflite")):
            mode = blob_path.stem
            blob = blob_path.read_bytes()
            latency = invoke_ms(blob, example, sessions=args.sessions, calls=args.calls)
            np.save(args.out / f"{export_dir.name}_{mode}_times.npy", latency.pop("times"))
            e2e = end_to_end_ms(blob, wavs, scaler, repeats=1)
            memory = peak_rss_mb(blob, example)
            row = {"run": export_dir.name, "mode": mode, "bytes": sizes[mode],
                   **latency, **{f"e2e_{k}": v for k, v in e2e.items()}, **memory}
            rows.append(row)
            print(f"{export_dir.name} {mode}: {latency['median_ms']:.4f} ms/patch, "
                  f"e2e {e2e['median_ms']:.2f} ms/clip", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "latency.csv", index=False)
    frame.to_json(args.out / "latency.json", orient="records", indent=2)


if __name__ == "__main__":
    main()
