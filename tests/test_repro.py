"""Regression tests that require neither the audio dataset nor TensorFlow."""

import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from machineear.repro import complete_run, prepare_inputs
from machineear.settings import SETTINGS
from machineear.stats import bootstrap_diff, bootstrap_multiseed


def test_interleaved_rows_preserve_perfect_rankings():
    a = pd.DataFrame(dict(clip_id=range(16), label=["normal", "anomaly"] * 8,
                          domain=["source", "source", "target", "target"] * 4,
                          score=[0, 1] * 8), index=np.arange(16) * 10)
    b = a.assign(score=1 - a.score)
    single = bootstrap_diff(a, b, n=25)
    multi = bootstrap_multiseed({11: a, 22: a}, {11: b, 22: b}, n=25)
    for result in (single, multi):
        assert result["diff"] > 0.5
        assert result["ci_low"] == result["ci_high"] == result["diff"]
    for wrong in [b.iloc[::-1], b.assign(domain="source"), b.assign(label="normal")]:
        with pytest.raises(ValueError):
            bootstrap_diff(a, wrong, n=1)
        with pytest.raises(ValueError):
            bootstrap_multiseed({1: a}, {1: wrong}, n=1)


def test_split_and_scaler_provenance(tmp_path):
    dest = tmp_path / "out"
    split = SETTINGS["split"]["manifest"]
    scaler = SETTINGS["scaler"]["file"]
    (tmp_path / split).write_bytes(b"original")
    np.savez(tmp_path / scaler, feature_config="config",
             split_sha256=hashlib.sha256(b"original").hexdigest())
    refits = []
    def fit(manifest, fan, cache, output):
        refits.append((manifest.read_bytes(), output))
    prepare_inputs(tmp_path, dest, tmp_path, "config", fit)
    assert (dest / scaler).read_bytes() == (tmp_path / scaler).read_bytes()
    assert not refits
    prepare_inputs(tmp_path, dest, tmp_path, "changed", fit)
    (dest / split).write_bytes(b"custom")
    prepare_inputs(tmp_path, dest, tmp_path, "config", fit)
    assert refits == [(b"original", dest / scaler), (b"custom", dest / scaler)]


def test_launcher_handles_missing_checkpoint_and_failure(tmp_path, monkeypatch):
    main = runpy.run_path(str(ROOT / "scripts/01_train_all.py"))["main"]
    main.__globals__.update(ROOT=tmp_path, RESULTS=tmp_path / "runs", LOG_DIR=tmp_path / "logs")
    monkeypatch.delenv("MACHINEEAR_DATA_ROOT", raising=False)
    args = ["train", "--models", "M0c", "--seeds", "11"]
    monkeypatch.setattr(sys, "argv", args)
    folder = tmp_path / "runs/M0c_seed11"
    folder.mkdir(parents=True)
    record = dict(model="M0c", seed=11, epochs_requested=40, epochs_run=2, threads=3, patience=8)
    (folder / "run.json").write_text(json.dumps(record))
    assert not complete_run(folder)
    calls = []
    def train(cmd, env, **kwargs):
        calls.append(cmd)
        assert env["MACHINEEAR_DATA_ROOT"] == str(tmp_path / "data")
        assert env["TF_NUM_INTRAOP_THREADS"] == "3"
        run = Path(cmd[-1]) / folder.name
        run.mkdir()
        (run / "best.weights.h5").write_bytes(b"weights")
        (run / "run.json").write_text(json.dumps(record))
        return subprocess.CompletedProcess(cmd, int(len(calls) > 1))
    monkeypatch.setattr(subprocess, "run", train)
    main()
    assert complete_run(folder, **record)
    main()
    assert len(calls) == 1
    args.extend(["--epochs", "41"])
    with pytest.raises(RuntimeError, match="Training failed"):
        main()
    assert complete_run(folder, **record)
    (folder / "best.weights.h5").write_bytes(b"")
    assert not complete_run(folder)
