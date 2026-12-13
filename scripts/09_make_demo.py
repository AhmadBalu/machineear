"""Render a short MP4 demo of the trained detector on real test clips."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from machineear.audio import FAN_ROOT, load_near_channel
from machineear.features import log_mel
from machineear.paths import OUTPUT_ROOT
from machineear.settings import SETTINGS

RAW = ROOT / "results" / "raw"
OUT = ROOT / "demo"
FFMPEG = shutil.which("ffmpeg") or r"C:\ffmpeg\ffmpeg.exe"
NAVY = "#1f3b57"
RED = "#c0504d"
BLUE = "#1f4e79"


def frame_dir():
    tmp = Path(tempfile.mkdtemp(prefix="machineear_demo_"))
    return tmp


def text_frame(ax, title, lines, color=NAVY):
    ax.set_facecolor("white")
    ax.axis("off")
    ax.text(0.5, 0.72, title, ha="center", va="center", fontsize=34, color=color, weight="bold")
    for i, line in enumerate(lines):
        ax.text(0.5, 0.55 - i * 0.09, line, ha="center", va="center", fontsize=17, color="#444444")


def render_clip(meta, score, threshold, n_frames=24):
    samples, sr = load_near_channel(FAN_ROOT / meta["path"])
    mel = log_mel(samples, sr)
    frames = []
    for k in range(n_frames):
        fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
        fig.patch.set_facecolor("white")
        ax.imshow(mel[:, : int(mel.shape[1] * (k + 1) / n_frames)], origin="lower",
                  aspect="auto", cmap="magma", extent=[0, 10, 0, 128])
        ax.set_xlim(0, 10); ax.set_ylim(0, 128)
        ax.set(title=f"{meta['clip_id']}  ({meta['domain']} domain)", xlabel="time (s)",
               ylabel="Mel bin")
        ax.set_facecolor("#111111")
        shown = min(score, score * (k + 1) / n_frames)
        fig.text(0.72, 0.55, "reconstruction score", fontsize=14, color="#444444")
        fig.text(0.72, 0.42, f"{shown:.3f}", fontsize=36, color=NAVY, weight="bold")
        fig.text(0.72, 0.34, f"alarm threshold {threshold:.3f}", fontsize=12, color="#666666")
        verdict = "ANOMALY" if score >= threshold else "NORMAL"
        color = RED if score >= threshold else BLUE
        if k == n_frames - 1:
            fig.text(0.72, 0.18, verdict, fontsize=30, color=color, weight="bold")
            fig.text(0.72, 0.10, f"true label: {meta['label']}", fontsize=13, color="#666666")
        fig.tight_layout(rect=[0, 0, 0.7, 1])
        path = FRAMES / f"f{len(order):04d}.png"
        fig.savefig(path, facecolor="white")
        plt.close(fig)
        order.append(path)


def main() -> None:
    global FRAMES, order
    scores_path = RAW / "scores" / "M1_seed11_p0.csv"
    if not scores_path.is_file():
        raise SystemExit("Run scripts/02_evaluate.py first")
    frame = pd.read_csv(scores_path)
    split = pd.read_csv(OUTPUT_ROOT / SETTINGS["split"]["manifest"], keep_default_na=False)
    metrics = pd.read_csv(RAW / "scores" / "M1_seed11_metrics.csv")
    threshold = float(metrics.query("condition == 'p0'")["threshold"].iloc[0])

    picked = pd.concat([
        frame.query("label == 'normal'").head(2),
        frame.query("label == 'anomaly'").head(3),
    ])
    info = picked.merge(split[["clip_id", "path"]], on="clip_id")

    OUT.mkdir(exist_ok=True)
    FRAMES = frame_dir()
    order = []

    # Title frames
    for _ in range(30):
        fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
        fig.patch.set_facecolor(NAVY)
        ax.axis("off"); ax.set_facecolor(NAVY)
        ax.text(0.5, 0.6, "MachineEar", ha="center", fontsize=48, color="white", weight="bold")
        ax.text(0.5, 0.45, "Noise-robust fan anomaly detection, on CPU",
                ha="center", fontsize=20, color="#dde6ef")
        ax.text(0.5, 0.28, "M1: 45k-parameter separable conv autoencoder  ·  M2: INT8",
                ha="center", fontsize=15, color="#ccd6e0")
        path = FRAMES / f"f{len(order):04d}.png"
        fig.savefig(path, facecolor=NAVY); plt.close(fig); order.append(path)

    for _, row in info.iterrows():
        render_clip(row, float(row["score"]), threshold)

    # Summary
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    text_frame(ax, "Results at 0 dB added noise", [
        "M1 detects anomalies from reconstruction error alone",
        "Same features and score for every model",
        f"Threshold = 95th percentile of validation normal scores = {threshold:.3f}",
        "Code, results and paper: github.com/AhmadBalu/machineear",
    ])
    for _ in range(45):
        path = FRAMES / f"f{len(order):04d}.png"
        fig.savefig(path); order.append(path)
    plt.close(fig)

    out = OUT / "machineear_demo.mp4"
    subprocess.run([FFMPEG, "-y", "-framerate", "12", "-i", str(FRAMES / "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(FRAMES, ignore_errors=True)
    print(f"Wrote {out} ({out.stat().st_size/2**20:.1f} MB, {len(order)} frames)")


if __name__ == "__main__":
    main()
