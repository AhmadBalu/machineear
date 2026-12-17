# Reference verification record

Each entry was opened at the publisher/arXiv page before citing. The "used for"
column states the claim the paper draws from it, so a reader can check that the
source supports the sentence.

| Key | Full reference | Verified at | Used for |
|---|---|---|---|
| purohit2019mimii | Purohit et al., "MIMII Dataset…", DCASE Workshop 2019, pp. 209–213 | arXiv:1909.09347 | Learn-from-normal protocol; noise degradation |
| nishida2026task2 | Nishida et al., "Description and Discussion on DCASE 2026 Challenge Task 2…" | arXiv:2606.01578; dcase.community/challenge2026 | Dataset, baseline architecture, noise theme |
| harada2023firstshot | Harada et al., "First-Shot Anomaly Sound Detection…", EUSIPCO 2023, pp. 191–195 | doi:10.23919/EUSIPCO58844.2023.10289721 | Selective Mahalanobis AE scoring; fixed autoencoder |
| koizumi2019unsupervised | Koizumi et al., "Unsupervised Detection of Anomalous Sound…", IEEE/ACM TASLP 27(1):212–224 | doi:10.1109/TASLP.2018.2877258; arXiv:1810.09133 | Neyman–Pearson justification of reconstruction scores |
| abbasi2021outernet | Abbasi et al., "OutlierNets…", Sensors 21(14):4805 | doi:10.3390/s21144805; arXiv:2104.00528 | Ultra-compact machine-specific autoencoders |
| chollet2017xception | Chollet, "Xception…", CVPR 2017, pp. 1251–1258 | CVF open access | Depthwise-separable convolution |
| howard2017mobilenets | Howard et al., "MobileNets…", arXiv:1704.04861 | arXiv:1704.04861 | Separable convolution for efficient models |
| jacob2018quantization | Jacob et al., "Quantization and Training…", CVPR 2018, pp. 2704–2713 | CVF open access | Affine integer-only inference |
| nagel2020adaptive | Nagel et al., "Up or Down?…", ICML 2020, PMLR 119:7197–7206 | PMLR proceedings | PTQ depends on rounding |
| warden2019tinyml | Warden & Situnayake, *TinyML*, O'Reilly, 2019 | Publisher page | Flash/SRAM budget argument |
| dcase2026dev | DCASE 2026 Task 2 Development Dataset, Zenodo 19336329 | doi:10.5281/zenodo.19336329 | Dataset (CC BY-NC-SA 4.0) |
| dcase2025dev | DCASE 2025 Task 2 Development Dataset, Zenodo 15097779 | doi:10.5281/zenodo.15097779; MD5 verified | Supplemental noise pool |

## Numerical claims and their files

| Claim in paper | Source file |
|---|---|
| M0 parameters 267,928; MACs 264,192 | `results/raw/runs/M0_seed11/run.json` |
| M1 parameters 44,962; MACs 507,200 | `results/raw/runs/M1_seed11/run.json` |
| pAUC/AUROC per model and condition | `results/raw/metrics_all.csv` |
| Bootstrap intervals and verdicts | `results/raw/analysis.json` |
| Export bytes | `results/raw/exports/*/sizes.json` |
| Latency medians, IQR, p95 | `results/raw/latency/latency.csv` |
| Overfit-one-batch result | `results/raw/overfit_batch.json` |
| Published comparisons (0.6145 / 0.4694) | DCASE 2026 Task 2 report (nishida2026task2) |
