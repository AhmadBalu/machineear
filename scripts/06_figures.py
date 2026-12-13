"""Create every paper and poster figure from the saved result files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
COLORS = {"M0": "#1f4e79", "M0c": "#7f7f7f", "M1": "#c0504d", "M2": "#4f8a4f"}
LABELS = {"M0": "M0 (dense)", "M0c": "M0c (control)", "M1": "M1 (conv, FP32)", "M2": "M2 (M1 INT8)"}
SNR_ORDER = ["native", "p10", "p5", "p0", "m5"]
SNR_LABEL = ["clean", "+10", "+5", "0", "−5"]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def load_metrics():
    path = RAW / "metrics_all.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def training_curves(records):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for model in ("M0", "M0c", "M1"):
        runs = [r for r in records.values() if r["base_model"] == model and r.get("channels") == 16]
        if not runs:
            continue
        curves = [np.asarray(r["history"]["val_loss"]) for r in runs]
        n = min(len(c) for c in curves)
        stack = np.stack([c[:n] for c in curves])
        epochs = np.arange(1, n + 1)
        ax.plot(epochs, stack.mean(axis=0), color=COLORS[model], label=LABELS[model])
        if len(curves) > 1:
            ax.fill_between(epochs, stack.min(axis=0), stack.max(axis=0),
                            color=COLORS[model], alpha=0.12, linewidth=0)
    ax.set(xlabel="Epoch", ylabel="Validation reconstruction MSE")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)
    save(fig, "fig2_training")


def pauc_curves(metrics):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(SNR_ORDER))
    for model in ("M0", "M1", "M2"):
        block = metrics.query("model == @model")
        if block.empty:
            continue
        means, stds = [], []
        for condition in SNR_ORDER:
            vals = block.query("condition == @condition")["pauc"]
            means.append(vals.mean() if len(vals) else np.nan)
            stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
        label = {"M1": "M1 (FP32)", "M2": "M2 (INT8)"}.get(model, LABELS[model])
        ax.errorbar(x, means, yerr=stds, marker="o", ms=3.5, lw=1.2, capsize=2,
                    color=COLORS[model], label=label)
    ax.set_xticks(x, SNR_LABEL)
    ax.set(xlabel="Added-noise SNR (dB)", ylabel="Pooled pAUC (max FPR 0.1)")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)
    save(fig, "fig3_pauc_snr")


def tradeoff(metrics, latency):
    if latency.empty:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    picks = [("M0", "M0", "fp32"), ("M0c", "M0c", "fp32"), ("M1", "M1", "fp32"), ("M2", "M2", "int8")]
    for model, family, mode in picks:
        block = metrics.query("model == @family and condition == 'p0'")
        if block.empty:
            continue
        rows = latency.query("run == @RUN and mode == @mode") if False else None
        lat = latency_values(family, mode)
        if lat is None:
            continue
        ax.scatter(lat, block["pauc"].mean(), s=42, color=COLORS[model], zorder=3)
        ax.annotate(model, (lat, block["pauc"].mean()), textcoords="offset points",
                    xytext=(5, 4), fontsize=8)
        if len(block) > 1:
            ax.errorbar(lat, block["pauc"].mean(), yerr=block["pauc"].std(ddof=1),
                        color=COLORS[model], capsize=2, lw=0.8)
    ax.set(xlabel="Median latency (ms per patch)", ylabel="pAUC at 0 dB")
    ax.grid(alpha=0.25, linewidth=0.6)
    save(fig, "fig4_tradeoff")


LAT = None


def latency_values(family, mode):
    if LAT is None or LAT.empty:
        return None
    runs = LAT["_run_map"].get(family)
    if not runs:
        return None
    for run in runs:
        row = LAT.query("run == @run and mode == @mode")
        if not row.empty:
            return float(row["median_ms"].iloc[0])
    return None


def score_distributions(names):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, condition in zip(axes, ("native", "p0")):
        plotted = False
        for family in ("M0", "M1"):
            runs = sorted(names.get(family, {}).values())
            frames = [pd.read_csv(RAW / "scores" / f"{r}_{condition}.csv")
                      for r in runs if (RAW / "scores" / f"{r}_{condition}.csv").is_file()]
            if not frames:
                continue
            frame = pd.concat(frames)
            for label, pos in (("normal", 0), ("anomaly", 1)):
                block = frame.query("label == @label")
                offset = -0.18 if family == "M0" else 0.18
                ax.boxplot(block["score"], positions=[pos + offset], widths=0.3,
                           showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=COLORS[family], alpha=0.55, linewidth=0.7),
                           medianprops=dict(color="black", linewidth=0.9),
                           whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7))
            plotted = True
        if plotted:
            ax.set_xticks([0, 1], ["Normal", "Anomaly"])
            ax.set_title("Clean" if condition == "native" else "Added noise, 0 dB")
            ax.set_ylabel("Clip reconstruction score")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COLORS["M0"], alpha=0.55, label="M0"),
               Patch(facecolor=COLORS["M1"], alpha=0.55, label="M1")]
    axes[0].legend(handles=handles, frameon=False, loc="upper left")
    save(fig, "fig5_scores")


def speed_errors():
    path = RAW / "error_speed.csv"
    if not path.is_file():
        return
    frame = pd.read_csv(path).query("speed != 'all'")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, condition in zip(axes, ("native", "p0")):
        block = frame.query("condition == @condition")
        speeds = ["1", "2", "3"]
        width = 0.35
        for i, model in enumerate(("M0", "M1")):
            means = [block.query("model == @model and speed == @s")["pauc"].mean() for s in speeds]
            ax.bar(np.arange(3) + (i - 0.5) * width, means, width, color=COLORS[model],
                   label=model, alpha=0.85)
        ax.set_xticks(np.arange(3), speeds)
        ax.set_title("Clean" if condition == "native" else "Added noise, 0 dB")
        ax.set_xlabel("Fan speed")
        ax.grid(alpha=0.2, axis="y", linewidth=0.6)
    axes[0].set_ylabel("pAUC")
    axes[0].legend(frameon=False)
    save(fig, "fig6_speed")


def main():
    global LAT
    records = {p.parent.name: json.loads(p.read_text()) for p in (RAW / "runs").glob("*/run.json")}
    metrics = load_metrics()
    lat = pd.read_csv(RAW / "latency" / "latency.csv") if (RAW / "latency" / "latency.csv").is_file() else pd.DataFrame()
    run_map = {}
    for name, rec in records.items():
        base = rec["base_model"]
        family = base if base in ("M0", "M0c") or rec.get("channels") == 16 else name
        run_map.setdefault(family, []).append(name)
    if not lat.empty:
        lat["_run_map"] = [run_map] * len(lat)
    LAT = lat
    names = {}
    for name, rec in records.items():
        base = rec["base_model"]
        family = base if base in ("M0", "M0c") or rec.get("channels") == 16 else name
        names.setdefault(family, {})[rec["seed"]] = name
    if records:
        training_curves(records)
    if not metrics.empty:
        pauc_curves(metrics)
        tradeoff(metrics, lat)
    score_distributions(names)
    speed_errors()


if __name__ == "__main__":
    main()
