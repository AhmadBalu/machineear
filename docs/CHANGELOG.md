# Changelog

## 1.0.0 — final submission (2026-12-13)

- End-to-end pipeline: data preparation, patch caches, training, scoring,
  quantization, latency benchmarking, bootstrap analysis, figures.
- Models: `M0` dense baseline (267,928 parameters), `M0c` capacity control
  (44,932), `M1` depthwise-separable convolutional autoencoder (44,962),
  `M2` full-INT8 TensorFlow Lite export of `M1`.
- Four added-noise conditions (+10, +5, 0, −5 dB) from a verified DCASE 2025
  noise pool, one noise realisation per clip shared across models.
- Ablations: capacity control (`M0c`) and compression strength
  (FP32/FP16/dynamic-range INT8/full INT8).
- Paired two-level bootstrap (10,000 replicates) for pAUC differences and a
  paired bootstrap for the latency ratio.
- Paper (ACL style, ≤10 pages + references), A1 poster from the course
  template, presentation deck, demo video, AI-use log and dataset card.

## 0.4.0 — preliminary results (2026-11-22)

- Week-1 pilot on 100 clips: five-epoch runs for `M0`, `M0c`, `M1`, an INT8
  export and CPU timing; published in the Colab notebook.
- Keras port of the DCASE dense baseline validated against the upstream
  PyTorch implementation (`equiv_check/`): identical features, forward pass
  within 4.5e-8, one Adam step and 50-step loss agreement within 2e-4.
- Provisional split and per-Mel scaler frozen (seed 11).

## 0.3.0 — prototype (2026-11-15)

- Feature extraction, patch framing, split writer, noise mixing utilities and
  DCASE metric wrappers.
- First architecture sketches for the separable convolutional autoencoder.

## 0.1.0 — proposal (2026-11-08)

- Research proposal, literature review, AI review report (91/100 formative).
