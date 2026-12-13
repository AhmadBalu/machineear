"""Refit the per-Mel standardiser on training-normal clips for this environment.

The split is unchanged; only the scaler constants depend on the feature
implementation (librosa version) and are therefore regenerated and hashed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from machineear.audio import FAN_ROOT, OUTPUT_ROOT
from machineear.features import fit_scaler
from machineear.settings import SETTINGS

if __name__ == "__main__":
    split = OUTPUT_ROOT / SETTINGS["split"]["manifest"]
    scaler = OUTPUT_ROOT / SETTINGS["scaler"]["file"]
    count = fit_scaler(split, FAN_ROOT, OUTPUT_ROOT / "feature_cache", scaler)
    print(f"Refit scaler on {count} training-normal clips -> {scaler}")
