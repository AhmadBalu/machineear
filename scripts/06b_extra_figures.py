"""Extra figures used by the poster, slides and demo video."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from machineear.audio import FAN_ROOT
from machineear.features import log_mel
from machineear.audio import load_near_channel
from machineear.paths import OUTPUT_ROOT
from machineear.settings import SETTINGS

RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})
BLUE, RED, GREY = "#1f4e79", "#c0504d", "#7f7f7f"


def spec(path, ax, title):
    samples, sr = load_near_channel(path)
    mel = log_mel(samples, sr)
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def problem_figure():
    split = pd.read_csv(OUTPUT_ROOT / SETTINGS["split"]["manifest"], keep_default_na=False)
    test = split.query("split == 'test'")
    normal = test.query("label == 'normal' and domain == 'source'").iloc[0]
    anomaly = test.query("label == 'anomaly' and domain == 'source'").iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.9))
    spec(FAN_ROOT / normal["path"], axes[0], "Normal, clean")
    spec(FAN_ROOT / anomaly["path"], axes[1], "Anomaly, clean")
    # noisy normal: reuse the cached noisy patch? render the mixture from the manifest
    from machineear.mixing import mix_file
    manifest = pd.read_csv(OUTPUT_ROOT / "mixture_manifest.csv")
    row = manifest.query("clip_id == @normal['clip_id'] and snr_db == 0").iloc[0]
    mix = mix_file(FAN_ROOT / normal["path"], OUTPUT_ROOT.parent / "noise_pool" / row["noise_file"],
                   0, float(row["offset_seconds"]))
    mel = log_mel(mix.waveform, 16000)
    axes[2].imshow(mel, origin="lower", aspect="auto", cmap="magma")
    axes[2].set_title("Normal, 0 dB noise", fontsize=9)
    axes[2].set_xticks([]); axes[2].set_yticks([])
    for ax in axes:
        ax.set_xlabel("time $\\rightarrow$", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_problem.png", dpi=300)
    plt.close(fig)


def arch_figure():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    fc=color, ec="black", lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.5)

    # M0 / M0c (top to bottom)
    ax.text(2.3, 2.8, "M0 / M0c: dense", ha="center", fontsize=8, weight="bold")
    m0_seq = [("flatten 640", "#eeeeee"), ("Dense 128×4 / 34", "#c9d9ea"),
              ("Dense 8", "#c9d9ea"), ("Dense 128×4 / 34", "#f3d9c9"),
              ("Dense 640", "#f3d9c9")]
    for i, (label, color) in enumerate(m0_seq):
        y = 2.35 - i * 0.45
        box(0.3, y, 2.6, 0.32, label, color)
        if i:
            ax.add_patch(FancyArrowPatch((1.6, y + 0.45), (1.6, y + 0.32),
                                         arrowstyle="-|>", lw=0.7, mutation_scale=8,
                                         color="black"))

    # M1 (top to bottom)
    ax.text(6.6, 2.8, "M1: depthwise-separable conv", ha="center", fontsize=8, weight="bold")
    seq = [("patch 5×128×1", "#eeeeee"), ("SepConv 16, s1×2", "#c9d9ea"),
           ("SepConv 16, s1×2", "#c9d9ea"), ("Dense 8", "#c9d9ea"),
           ("Dense 5×32×16", "#f3d9c9"), ("Up + SepConv ×2", "#f3d9c9"),
           ("Conv 1×1", "#f3d9c9")]
    for i, (label, color) in enumerate(seq):
        y = 2.35 - i * 0.33
        box(5.1, y, 3.0, 0.25, label, color)
        if i:
            ax.add_patch(FancyArrowPatch((6.6, y + 0.33), (6.6, y + 0.25),
                                         arrowstyle="-|>", lw=0.7, mutation_scale=8,
                                         color="black"))
    fig.savefig(FIG / "fig_arch.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def bars(metrics):
    block = metrics.query("condition == 'p0'")
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    order = [m for m in ("M0", "M0c", "M1", "M2") if m in set(block["model"])]
    means = [block.query("model == @m")["pauc"].mean() for m in order]
    stds = [block.query("model == @m")["pauc"].std(ddof=1) if len(block.query("model == @m")) > 1 else 0
            for m in order]
    colors = [BLUE, GREY, RED, "#4f8a4f"][:len(order)]
    ax.bar(order, means, yerr=stds, capsize=3, color=colors, alpha=0.9)
    ax.set(ylabel="pAUC at 0 dB", ylim=(0.5, max(means) + 0.05))
    ax.grid(alpha=0.2, axis="y", linewidth=0.6)
    ax.set_title("Detection quality", fontsize=9)
    fig.savefig(FIG / "fig8_bars.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def demo_panel(seed_run="M1_seed11"):
    scores = RAW / "scores" / f"{seed_run}_p0.csv"
    if not scores.is_file():
        return
    frame = pd.read_csv(scores)
    normal = frame.query("label == 'normal'").iloc[0]
    anomaly = frame.query("label == 'anomaly'").sort_values("score").iloc[0]
    split = pd.read_csv(OUTPUT_ROOT / SETTINGS["split"]["manifest"], keep_default_na=False)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2),
                             gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for ax, row, title in ((axes[0], normal, "Normal clip"), (axes[1], anomaly, "Anomaly clip")):
        meta = split.query("clip_id == @row['clip_id']").iloc[0]
        spec(FAN_ROOT / meta["path"], ax, title)
        ax.set_title(f"{title}\nscore {row['score']:.3f}", fontsize=8)
    ax = axes[2]
    values = frame["score"].to_numpy()
    ax.hist(values, bins=24, color=BLUE, alpha=0.6, label="all clips")
    ax.axvline(normal["score"], color=GREY, lw=1.2, label="normal example")
    ax.axvline(anomaly["score"], color=RED, lw=1.2, label="anomaly example")
    ax.set(xlabel="clip score", ylabel="clips")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_demo.png", dpi=300)
    plt.close(fig)



def poster_curves():
    records = {p.parent.name: json.loads(p.read_text())
               for p in (RAW / "runs").glob("*/run.json")}
    metrics_path = RAW / "metrics_all.csv"
    if not records or not metrics_path.is_file():
        return
    metrics = pd.read_csv(metrics_path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 1.9))
    ax = axes[0]
    for model, color in (("M0", BLUE), ("M1", RED)):
        runs = [r for r in records.values()
                if r["base_model"] == model and r.get("channels") == 16]
        if not runs:
            continue
        curves = [np.asarray(r["history"]["val_loss"]) for r in runs]
        n = min(len(c) for c in curves)
        stack = np.stack([c[:n] for c in curves])
        epochs = np.arange(1, n + 1)
        ax.plot(epochs, stack.mean(axis=0), color=color, label=model, lw=1.2)
        ax.fill_between(epochs, stack.min(axis=0), stack.max(axis=0), color=color, alpha=0.15, lw=0)
    ax.set(xlabel="epoch", ylabel="validation MSE")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1]
    order = ["native", "p10", "p5", "p0", "m5"]
    ticks = ["clean", "+10", "+5", "0", "−5"]
    for model, color in (("M0", BLUE), ("M1", RED), ("M2", "#4f8a4f")):
        block = metrics.query("model == @model")
        if block.empty:
            continue
        means = [block.query("condition == @c")["pauc"].mean() for c in order]
        stds = [block.query("condition == @c")["pauc"].std(ddof=1) for c in order]
        ax.errorbar(range(5), means, yerr=stds, marker="o", ms=3, lw=1.1, capsize=2,
                    color=color, label=model)
    ax.set_xticks(range(5), ticks)
    ax.set(xlabel="added-noise SNR (dB)", ylabel="pooled pAUC")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_poster_curves.png", dpi=300)
    plt.close(fig)


def main():
    problem_figure()
    arch_figure()
    metrics = RAW / "metrics_all.csv"
    if metrics.is_file():
        bars(pd.read_csv(metrics))
    demo_panel()
    poster_curves()


if __name__ == "__main__":
    main()
