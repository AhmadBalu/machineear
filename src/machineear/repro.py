"""Inputs and completion checks shared by the command-line pipeline."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .settings import SETTINGS


def prepare_inputs(frozen: Path, output: Path, fan: Path, feature_config: str, fit_scaler):
    """Restore the split on fresh installs. Never replace a custom split."""
    output.mkdir(parents=True, exist_ok=True)
    split = output / SETTINGS["split"]["manifest"]
    scaler = output / SETTINGS["scaler"]["file"]
    if not split.exists():
        shutil.copyfile(frozen / split.name, split)
    digest = hashlib.sha256(split.read_bytes()).hexdigest()
    candidate = scaler if scaler.exists() else frozen / scaler.name
    if candidate.is_file():
        with np.load(candidate, allow_pickle=False) as data:
            matches = (data["split_sha256"].item() == digest
                       and data["feature_config"].item() == feature_config)
        if matches:
            if candidate != scaler:
                shutil.copyfile(candidate, scaler)
            return
    print("Fitting the scaler on training normals for this split and feature configuration.")
    fit_scaler(split, fan, output / "feature_cache", scaler)


def complete_run(folder: Path, **expected) -> bool:
    """Tracked run summaries alone cannot be used to resume training."""
    try:
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        weights = folder / "best.weights.h5"
        return (isinstance(record, dict) and weights.is_file() and weights.stat().st_size > 0
                and record.get("epochs_run", 0) > 0
                and all(record.get(k) == v for k, v in expected.items()))
    except (OSError, ValueError, TypeError):
        return False
