"""Sanity check: each model must be able to overfit a single fixed batch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import tensorflow as tf
from tensorflow import keras

from machineear.data import load_condition
from machineear.models import BUILDERS, build_m1
from machineear.paths import RESULTS_ROOT


def main() -> None:
    patches, _ = load_condition("native", "train")
    batch = np.ascontiguousarray(patches[:32])[..., None]
    results = {}
    for name, builder in (("M0", BUILDERS["M0"]), ("M1", build_m1)):
        keras.utils.set_random_seed(0)
        model = builder()
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        history = model.fit(batch, batch, batch_size=32, epochs=800, verbose=0)
        first, last = history.history["loss"][0], history.history["loss"][-1]
        results[name] = {"first_loss": first, "final_loss": last,
                         "passed": bool(last < 0.02)}
        print(f"{name}: {first:.4f} -> {last:.4f} ({'PASS' if last < 0.02 else 'FAIL'})")
    out = RESULTS_ROOT / "raw" / "overfit_batch.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    if not all(r["passed"] for r in results.values()):
        raise SystemExit("Overfit-one-batch test failed")


if __name__ == "__main__":
    main()
