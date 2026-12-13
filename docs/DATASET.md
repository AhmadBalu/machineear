# Data card — DCASE 2026 Task 2 (Fan) with DCASE 2025 supplemental noise

## Primary dataset

| Item | Value |
|---|---|
| Name | DCASE 2026 Challenge Task 2 development set, machine type `fan` |
| Source | Zenodo record 19336329, `dev_fan.zip` |
| DOI | https://doi.org/10.5281/zenodo.19336329 |
| License | CC BY-NC-SA 4.0 |
| Files used | 1,200 WAV clips (1,000 train-normal, 200 test) |
| Audio | 16 kHz, 16-bit stereo, 10.0 s per clip; channel 0 (near microphone) used |
| Labels | Train clips normal only; test clips normal/anomaly × source/target domain |
| Attributes | `attributes_00.csv` (file name, `d1p` = speed, `d1v` = 1/2/3) |

Test composition: 50 source-normal, 50 source-anomaly, 50 target-normal,
50 target-anomaly clips. Train composition: 990 source-normal and 10
target-normal clips, three fan speeds (1/2/3).

### Split (frozen, seed 11)

| Split | Clips | Content |
|---|---|---|
| Train | 802 | 792 source-normal + 10 target-normal |
| Validation | 198 | Held-out source-normal (model selection, scaler, threshold) |
| Test | 200 | 50 per domain × label cell, never used for tuning |

The split manifest is `splits/split_provisional_clip.csv` (SHA-256 recorded by
the patch-cache metadata). The release provides no session IDs, so the split
is clip-level: related recordings could cross the split. This is stated as a
limitation in the paper.

## Added noise

| Item | Value |
|---|---|
| Name | DCASE 2025 Task 2 development set, Fan, `supplemental/section_00_noise_*.wav` |
| Source | Zenodo record 15097779, `dev_fan.zip` (MD5 `61b6aae6d5ebb8cb937faa86741fbf47`, verified) |
| License | CC BY-NC-SA 4.0 |
| Files | 100 noise-only clips, 10 s, 16 kHz mono |
| Mixing | Additive white-noise-free real noise, SNR +10/+5/0/−5 dB re. clip RMS, one noise file and circular offset per test clip reused across SNRs, peak-normalised to avoid clipping |
| Manifest | `data/machineear/mixture_manifest.csv` (clip, noise file, SNR, offset) |

The noise pool is external to the Fan recordings themselves: it is the Fan
machine type from the previous challenge edition, so it contains fan-like
stationary noise plus recording-room noise. No overlap check with the 2026
recordings was published by the organisers; hashes of the noise files are
stored in `data/noise_pool/noise_manifest_source.csv`.

## Features

* 128-bin log-Mel, `n_fft=1024`, `hop_length=512`, Hann window, Slaney norm,
  log floor `2.220446e-16`, 16 kHz.
* 313 frames per 10 s clip → 309 patches of 5 consecutive frames (stride 1),
  shape `(5, 128)`, time-major flatten compatible with the DCASE baseline.
* Per-Mel-bin z-score fitted on the **training-normal** frames only
  (251,026 frames from 802 clips).

## Known limitations

1. No session/recording IDs, so validation and test clips may share sessions.
2. One machine type (Fan), one microphone channel, one dataset release.
3. Added noise is synthetic mixing, not recordings of the same fan in noise.
4. Ten target-normal clips in training: the target domain is not fully unseen.
5. The provisional split is unstratified; the paper reports per-domain metrics
   so domain imbalance is visible.
