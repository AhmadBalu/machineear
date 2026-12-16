# MachineEar

Noise-robust acoustic anomaly detection with tiny autoencoders on the DCASE
2026 Task 2 **Fan** data. Course project for **CS4085 Deep Learning**, Group 3,
Effat College of Engineering (Fall 2026).

**Repository:** https://github.com/AhmadBalu/machineear  
**Portfolio / project page:** https://mbakri-1.github.io/machineear/

The repository contains the full research pipeline: deterministic data
preparation, three reconstruction models, four TensorFlow Lite export modes,
CPU latency benchmarking, paired bootstrap analysis, and every table and figure
in the paper.

| Model | What it is | Trainable params |
|---|---|---|
| `M0` | Published DCASE dense autoencoder baseline (Keras port, equivalence-checked) | 267,928 |
| `M0c` | Dense capacity control matched to `M1` within 0.1% | 44,932 |
| `M1` | Depthwise-separable convolutional autoencoder | 44,962 |
| `M2` | `M1` exported to full-INT8 TensorFlow Lite (post-training quantization) | 44,962 |

## Results at a glance

Measured on the 200-clip Fan test set; pAUC is pooled partial AUC at max FPR 0.1.

| Model | Params | File | pAUC clean | pAUC 0 dB | AUROC 0 dB |
|---|---|---|---|---|---|
| M0 dense baseline | 267,928 | 1.020 MB | 0.541 | 0.495 | 0.455 |
| M0c capacity control | 44,932 | 0.174 MB | 0.525 | 0.496 | 0.450 |
| M1 conv AE (FP32) | 44,962 | 0.180 MB | 0.522 | 0.492 | 0.459 |
| M2 INT8 (M1 + PTQ) | 44,962 | 0.121 MB | 0.522 | 0.486 | 0.456 |

- **H1 (quality): not supported** — M1 − M0 at 0 dB = -0.3 pAUC points (95% CI -1.7 to +1.4).
- **H2 (cost): not supported** — size ratio 0.67, latency ratio 1.34, pAUC change -0.5 points.
- Full tables: `results/tables/`, raw metrics: `results/raw/`, bootstrap: `results/raw/analysis.json`.

## Repository layout

```
src/machineear/       library: audio, features, split, mixing, models, data,
                      train, evaluate, quantize, benchmark, stats
scripts/              numbered end-to-end pipeline
splits/               frozen split manifest and per-Mel scaler
configs/              experiment settings
results/              raw metrics, tables, figures, TFLite exports
paper/                ACL-style LaTeX source and compiled PDF
poster/, slides/      A1 poster and presentation deck
demo/                 M1 FP32 score replay on clean and 0 dB clips
docs/                 dataset card, decisions log, experiment log, AI log
tests/                unit tests
```

## Demo and poster

[Watch the 28-second replay](demo/machineear_demo.mp4) or [open the A1 poster](poster/poster.pdf).
The replay uses stored M1 FP32 scores from seed 11. It shows the first healthy and
faulty clips by ID, then summarizes all 200 recordings. At 0 dB, all 100 healthy
clips triggered false alarms. The poster reports model comparisons averaged
over seeds 11, 22 and 33. M2 is the separate INT8 export.

From the repository root, run `python scripts/poster_charts.py` to rebuild the
score panels and `python scripts/09_make_demo.py` to render the silent replay.
These steps use the tracked scores and Table 2, Pillow, and Arial or DejaVu Sans.
The video script also requires FFmpeg with libx264 on PATH. Run
`python scripts/07_make_poster.py` to refresh the editable poster.

## Setup

Python 3.12+ (developed on 3.14). CPU-only TensorFlow is sufficient; the
reported runs used an Intel i7-10700K (8 cores) and no GPU.

```bash
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell uses .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Data

1. Download the DCASE 2026 Task 2 development set (Fan) from Zenodo record
   [19336329](https://doi.org/10.5281/zenodo.19336329) and unpack `dev_fan.zip`
   so that the clips live under
   `data/dcase2026t2/dev_data/raw/fan/{train,test}/`.
2. Download the DCASE 2025 development set (Fan) from Zenodo record
   [15097779](https://doi.org/10.5281/zenodo.15097779) for the supplemental
   noise pool.
3. Point `MACHINEEAR_DATA_ROOT` at the folder that contains `dcase2026t2/`
   (defaults to `./data`), then run:

```bash
python scripts/00_prepare_data.py --noise-zip /path/to/dev_fan.zip
```

This verifies the noise archive MD5, extracts the 100 noise clips, builds the
mixture manifest (seed 11) and prepares the patch caches. Use the **2025**
archive for `--noise-zip`. The script copies the frozen split from `splits/`
when missing and checks the scaler against the split hash and feature settings.
It refits incompatible scalers using training normals only. If upgrading an
existing cache, rerun preparation with `--force-cache`. Audio stays local.

## Reproduce every result

```bash
# 1. Train all models and seeds (three seeds each; ~4 CPU-hours total)
python scripts/01_train_all.py --models M0 M0c M1 --seeds 11 22 33 \
    --epochs 40 --jobs 3

# 2. Score all conditions (clean, +10, +5, 0, -5 dB)
python scripts/02_evaluate.py

# 3. Export FP32/FP16/dynamic/INT8 and score the exports
python scripts/03_export_quantize.py

# 4. Benchmark latency and memory
python scripts/04_benchmark.py

# 5. Tables, bootstrap intervals, hypothesis verdicts
python scripts/05_analyze.py

# 6. Figures
python scripts/06_figures.py

# 7. Additional figures, poster, slides and report assets
python scripts/06b_extra_figures.py
python scripts/07_make_poster.py
python scripts/08_make_slides.py
python scripts/14_stage_paper_assets.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
```

Run from the repository root. Use a fresh checkout to reproduce the experiment
without replacing local results. The tracked summaries omit Keras checkpoints.
Training resumes only with matching run settings and a nonempty weights file.
Use a fresh results directory after changing the data or model. Each failed
job reports its log under `results/raw/logs/`. PDF compilation requires LaTeX
with BibTeX. Audio preparation and training are unnecessary for inspecting
the stored scores or running the statistical tests.

## Hardware and cost

Measured on this machine:

- Intel Core i7-10700K, 8 cores / 16 threads, 48 GB RAM, Windows 11.
- TensorFlow 2.22 (CPU), Keras 3.16, oneDNN enabled, 5 intra-op threads for M0 and M1,
  3 for M0c, 1 for latency. Use `--threads N` to override training defaults.
- Median epoch cost: see `results/raw/runs/*/run.json`.

## Licences and attribution

- Code: MIT (see `LICENSE` for the upstream baseline licence notice).
- Data: DCASE 2026 Task 2 and DCASE 2025 Task 2, CC BY-NC-SA 4.0. The data are
  not redistributed here.
- The dense baseline follows the DCASE 2026 baseline repository; the Keras port
  is validated in `docs/EXPERIMENTS.md` (port equivalence, max |Δ| = 4.5e-8).

## Citation

```bibtex
@misc{machineear2026,
  title  = {MachineEar: Compact Convolutional Autoencoders and INT8 Quantization
            for Noise-Robust Fan Anomaly Detection},
  author = {Hakim, Ahmad and Balubaid, Ahmad and Fouad, Mohammad and
            Altazi, Mohammad and Alkhalili, Faisal},
  year   = {2026},
  note   = {CS4085 Deep Learning, Effat University}
}
```
