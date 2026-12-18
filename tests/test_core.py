import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_model_shapes_and_budget():
    from machineear.models import build_m0, build_m0c, build_m1, macs_per_patch, param_counts

    m0, m0c, m1 = build_m0(), build_m0c(), build_m1()
    assert m0.output_shape == (None, 5, 128, 1)
    assert m1.output_shape == (None, 5, 128, 1)
    counts = {name: param_counts(model)["trainable"]
              for name, model in (("M0", m0), ("M0c", m0c), ("M1", m1))}
    assert counts["M0"] == 267_928
    assert abs(counts["M0c"] - counts["M1"]) / counts["M1"] < 0.05
    # M1 is smaller than M0 but not cheaper in MACs: the paper's central trade-off.
    assert macs_per_patch(m1) > macs_per_patch(m0)
    # Hand count; strided depthwise layers are counted at their output resolution.
    assert (macs_per_patch(m0), macs_per_patch(m0c), macs_per_patch(m1)) == (264_192, 44_064, 507_200)


def test_clip_score_is_mean_patch_mse():
    from machineear.metrics import clip_score

    patches = np.zeros((3, 5, 128), dtype=np.float32)
    recon = np.ones_like(patches)
    recon[0] = 0.0
    assert clip_score(patches, recon) == 2 / 3


def test_evaluate_fan_requires_both_domains():
    from machineear.metrics import evaluate_fan

    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    domains = np.array(["source", "source", "target", "target"])
    result = evaluate_fan(labels, scores, domains)
    assert result["auroc_pooled"] == 1.0
    assert 0.5 <= result["pauc"] <= 1.0


def test_mix_waveforms_hits_requested_snr():
    from machineear.mixing import mix_waveforms

    rng = np.random.default_rng(0)
    reference = rng.normal(size=16000).astype(np.float32)
    noise = rng.normal(size=16000).astype(np.float32)
    mix = mix_waveforms(reference, noise, 0.0)
    ratio = 20 * np.log10(np.sqrt(np.mean(mix.reference ** 2)) /
                          np.sqrt(np.mean(mix.noise ** 2)))
    assert abs(ratio) < 1e-3


def test_pauc_bootstrap_is_deterministic_and_paired():
    import pandas as pd

    from machineear.stats import bootstrap_diff

    rng = np.random.default_rng(3)
    labels = np.array(["normal", "anomaly"] * 40)
    domains = np.array(["source", "target"] * 40)
    frame = pd.DataFrame({"clip_id": [f"c{i}" for i in range(80)], "label": labels,
                          "domain": domains})
    a = frame.assign(score=rng.normal(size=80) + (labels == "anomaly") * 1.5)
    b = frame.assign(score=rng.normal(size=80) + (labels == "anomaly") * 0.5)
    first = bootstrap_diff(a, b, n=200)
    second = bootstrap_diff(a, b, n=200)
    assert first == second
    assert first["ci_low"] <= first["diff"] <= first["ci_high"]


def test_frozen_scaler_matches_committed_split_bytes():
    import hashlib

    splits = Path(__file__).resolve().parents[1] / "splits"
    with np.load(splits / "scaler_provisional_clip.npz", allow_pickle=False) as scaler:
        expected = scaler["split_sha256"].item()
    # A line-ending conversion on checkout would silently force a scaler refit.
    assert hashlib.sha256((splits / "split_provisional_clip.csv").read_bytes()).hexdigest() == expected
