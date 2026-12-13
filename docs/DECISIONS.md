# Decisions log

Every deviation from the approved proposal, and every technical choice that
affects the results, is recorded here with its reason and its effect.

## D1 — Noise source: DCASE 2025 Fan supplemental noise (as proposed, verified)

**Proposal:** added-noise tests at +10/+5/0/−5 dB using a verified DCASE 2025
noise-only pool, with an overlap check and identical noise offsets across models.

**What was found:** the 2025 development archives, not a separate "noise-only"
release, contain the noise recordings: `fan/supplemental/section_00_noise_*.wav`
inside `dev_fan.zip` (Zenodo 15097779). The archive MD5
`61b6aae6d5ebb8cb937faa86741fbf47` matches the checksum published by DCASE.

**Decision:** extract those 100 noise clips, store per-file MD5s, and mix them
additively at the four SNRs. One noise file and one *circular* offset are drawn
per test clip (seed 11) and reused at every SNR, so noise is never a confound
between conditions or models.

**Effect:** the intended experiment is preserved. Limitation: the noise is from
the previous challenge edition's Fan recordings, not from the 2026 sessions;
this is reported as a limitation, not hidden.

## D2 — Scaler refit under the local feature stack

**Proposal:** reuse the frozen per-Mel scaler.

**Problem:** the stored scaler was fitted with librosa 0.11.0 and refuses to load
under librosa 1.0.1 (the scaler stores a feature-config hash). Refitting was
preferred to silently ignoring the version check, because the Mel filterbank
could differ.

**Decision:** refit the per-Mel z-score on the same 802 training-normal clips
and record the new `splits/scaler_provisional_clip.npz`. Feature extraction
itself was previously verified bit-identical (max |Δ| = 0.0) against the
upstream DCASE loader on six clips spanning all fan speeds (`equiv_check/`).

**Effect:** training is self-consistent; the report states the scaler is fitted
on training normals only, so no leakage is introduced.

## D3 — BatchNorm added to M1

**Proposal/pilot:** the Week-1 pilot M1 had no normalisation layers.

**Decision:** add BatchNorm after every separable convolution (encoder and
decoder), matching M0's use of BatchNorm. Parameters change from 44,834 to
44,962 (+0.3%).

**Why:** without normalisation the convolutional encoder diverged at the pilot
learning rate; M0 and M1 must also be trained under comparable optimisation
conditions for a fair comparison. The change is an optimisation detail, not a
change of the research idea; it is listed as such in the paper.

## D4 — Training budget and seeds

**Proposal:** up to 100 epochs, five seeds (11, 22, 33, 44, 55).

**Constraint:** TensorFlow ≥ 2.11 has no GPU support on native Windows, so all
training runs on the CPU of an i7-10700K (8 cores / 16 threads). A measured
epoch costs roughly 16 s (M0) to 40 s (M1), i.e. 15–45 min per 60-epoch run.

**Decision:** maximum 60 epochs with early stopping (patience 8, restore best
weights), seeds 11/22/33 for all models, and seeds 44/55 added for M1 if time
allows. Every run logs its exact epoch count and wall-clock time. The course
requires at least three seeds; three are guaranteed for every model.

## D5 — Quantization variants (ablation), INT8 remains M2

**Proposal:** post-training full-INT8 export of M1 as M2.

**Decision:** keep full-INT8 as the M2 configuration, and additionally export
FP32, FP16 and dynamic-range INT8. These are an ablation of *compression
strength*, exactly the "different compression strengths" experiment the brief
suggests, and they let the paper show that the size/latency dividend of INT8
depends on how much of a tiny model is weights rather than fixed overhead.

## D6 — Statistics

**Proposal:** 10,000 paired bootstrap resamples over seeds and clips.

**Decision:** implemented as a two-level bootstrap: each replicate resamples
training seeds with replacement, then clips within `(domain, label)` strata with
replacement, scoring pAUC (max FPR 0.1) on the pooled resample. Marginal 95%
intervals are percentile intervals. For latency, a paired bootstrap over the
1,000 timed invocations gives a median-ratio interval. All seeds recorded.

## D7 — Metric definition

pAUC is scikit-learn's `roc_auc_score(max_fpr=0.1)`, the *standardised* partial
AUC (0.5–1.0 scale, as in DCASE Task 2), so "two points" = 0.02 exactly as in
the proposal. AUROC is reported pooled and per domain. The alarm threshold is
the 95th percentile of **validation** source-normal clip scores; recall and
false-positive rate at that threshold are reported per domain, but no test
label is used to set it.

## D8 — Report format

The course guideline for the final report (Part 1) requires an ACL-style
research paper of at most 10 pages excluding references, real LaTeX tables, and
mean ± std over at least three seeds. The paper therefore follows the guideline
rather than the longer thesis structure in the general master prompt.

## D9 — Repository layout

The original folder mixed the upstream DCASE baseline (PyTorch, 700 MB of data)
with the project. The submitted repository keeps only MachineEar code,
manifests, result files and the paper/poster/slides; data and weights are
reproduced by scripts. The upstream baseline is credited, not vendored.
