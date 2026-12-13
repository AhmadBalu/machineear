"""Inject the measured result table and hypothesis verdicts into README.md."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
README = ROOT / "README.md"

MODEL_LABEL = {"M0": "M0 dense baseline", "M0c": "M0c capacity control",
               "M1": "M1 conv AE (FP32)", "M2": "M2 INT8 (M1 + PTQ)"}


def main() -> None:
    metrics = pd.read_csv(RAW / "metrics_all.csv")
    analysis = json.loads((RAW / "analysis.json").read_text())
    sizes = {}
    for run in (RAW / "exports").glob("*"):
        path = run / "sizes.json"
        if path.is_file():
            sizes[run.name] = json.loads(path.read_text())

    rows = ["| Model | Params | File | pAUC clean | pAUC 0 dB | AUROC 0 dB |",
            "|---|---|---|---|---|---|"]
    for model in ("M0", "M0c", "M1", "M2"):
        block = metrics.query("model == @model")
        if block.empty:
            continue
        clean = block.query("condition == 'native'")["pauc"]
        zero = block.query("condition == 'p0'")["pauc"]
        auroc = block.query("condition == 'p0'")["auroc_pooled"]
        base = "M1" if model == "M2" else model
        export = sizes.get(f"{base}_seed11", {})
        size = export.get("int8" if model == "M2" else "fp32")
        params = export.get("params_trainable")
        rows.append(
            f"| {MODEL_LABEL[model]} | {params:,} | {size/2**20:.3f} MB | "
            f"{clean.mean():.3f} | {zero.mean():.3f} | {auroc.mean():.3f} |"
            if params and size else f"| {MODEL_LABEL[model]} | — | — | — | — | — |")

    h1 = analysis["h1"].get("vs_M0_0dB") or {}
    h2 = analysis["h2"]
    lat = h2.get("latency_ratio") or {}
    loss = h2.get("pauc_loss") or {}
    verdicts = analysis.get("verdicts", {})
    lines = [
        "## Results at a glance",
        "",
        "Measured on the 200-clip Fan test set; pAUC is pooled partial AUC at max FPR 0.1.",
        "",
        *rows,
        "",
        f"- **H1 (quality): {'supported' if verdicts.get('H1_supported') else 'not supported'}** — "
        f"M1 − M0 at 0 dB = {h1.get('diff', float('nan'))*100:+.1f} pAUC points "
        f"(95% CI {h1.get('ci_low', float('nan'))*100:+.1f} to {h1.get('ci_high', float('nan'))*100:+.1f}).",
        f"- **H2 (cost): {'supported' if verdicts.get('H2_supported') else 'not supported'}** — "
        f"size ratio {h2.get('size_ratio', float('nan')):.2f}, latency ratio "
        f"{lat.get('ratio', float('nan')):.2f}, pAUC change {loss.get('diff', float('nan'))*100:+.1f} points.",
        "- Full tables: `results/tables/`, raw metrics: `results/raw/`, bootstrap: `results/raw/analysis.json`.",
        "",
    ]
    text = README.read_text(encoding="utf-8")
    start = text.index("## Results at a glance")
    end = text.index("## Repository layout")
    README.write_text(text[:start] + "\n".join(lines) + "\n" + text[end:], encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
