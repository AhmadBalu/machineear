# MachineEar

Noise-robust acoustic anomaly detection with tiny autoencoders on the DCASE
2026 Task 2 **Fan** data. Course project for **CS4085 Deep Learning**, Group 3,
Effat College of Engineering (Fall 2026).

**Repository:** https://github.com/AhmadBalu/machineear  
**Portfolio / project page:** https://github.com/AhmadBalu/machineear#readme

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

_Generated from `results/` — see the paper (`paper/`)._

- Best detection: `M1` at 0 dB added noise, pooled pAUC (max FPR 0.1) = see
  `results/tables/table2_main.csv`.
- Hypothesis outcomes: `results/raw/analysis.json`.
- All numbers reported in the paper are read from `results/raw/*.csv` by
  `scripts/05_analyze.py`; no value is typed by hand.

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
demo/                 short inference demo video
docs/                 dataset card, decisions log, experiment log, AI log
tests/                unit tests
```

## Setup

Python 3.12+ (developed on 3.14). CPU-only TensorFlow is sufficient; the
reported runs used an Intel i7-10700K (8 cores) and no GPU.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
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
mixture manifest (seed 11), refits the per-Mel scaler if needed
(`scripts/00b_refit_scaler.py`), and writes the patch caches. No audio file is
stored in git.

## Reproduce every result

```bash
# 1. Train all models and seeds (three seeds each; ~4 CPU-hours total)
python scripts/01_train_all.py --models M0 M0c M1 --seeds 11 22 33 \
    --epochs 40 --jobs 2 --threads 7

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

# 7. Paper, poster, slides
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Every script is resumable: finished runs are skipped, and caches are keyed by
the hashes of the feature config, split and noise manifest.

## Hardware and cost

Measured on this machine:

- Intel Core i7-10700K, 8 cores / 16 threads, 48 GB RAM, Windows 11.
- TensorFlow 2.22 (CPU), Keras 3.16, oneDNN enabled, 8 intra-op threads for
  training, 1 thread for latency.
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
