"""Score clips with a Keras model or a TensorFlow Lite flatbuffer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import CONDITIONS, clip_slices, load_condition
from .metrics import evaluate_fan
from .settings import SETTINGS

MAX_FPR = SETTINGS["evaluation"]["max_fpr"]
PERCENTILE = SETTINGS["evaluation"]["threshold_percentile"]


def keras_reconstructor(model, batch: int = 2048):
    def reconstruct(patches: np.ndarray) -> np.ndarray:
        out = []
        for start in range(0, len(patches), batch):
            out.append(model(patches[start:start + batch][..., None], training=False).numpy())
        return np.concatenate(out)
    return reconstruct


def tflite_reconstructor(flatbuffer: bytes, batch: int = 2048):
    import tensorflow as tf

    engine = tf.lite.Interpreter(model_content=flatbuffer, num_threads=1)
    engine.allocate_tensors()
    inp, out = engine.get_input_details()[0], engine.get_output_details()[0]
    integer = inp["dtype"] == np.int8
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]

    def reconstruct(patches: np.ndarray) -> np.ndarray:
        results = []
        for start in range(0, len(patches), batch):
            chunk = patches[start:start + batch].astype(np.float32)
            if chunk.ndim == 3:
                chunk = chunk[..., None]
            if integer:
                chunk = np.clip(np.rint(chunk / in_scale + in_zero), -128, 127).astype(np.int8)
            for sample in chunk:
                engine.set_tensor(inp["index"], sample[None])
                engine.invoke()
                value = engine.get_tensor(out["index"])[0]
                if integer:
                    value = (value.astype(np.float32) - out_zero) * out_scale
                if value.ndim == 3 and value.shape[-1] == 1:
                    value = value[..., 0]
                results.append(value)
        return np.stack(results)
    return reconstruct


def clip_scores(reconstruct, patches: np.ndarray, index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row, start, stop in clip_slices(index):
        recon = np.asarray(reconstruct(np.asarray(patches[start:stop], dtype=np.float32)))
        target = np.asarray(patches[start:stop], dtype=np.float32)
        if recon.ndim == target.ndim + 1 and recon.shape[-1] == 1:
            recon = recon[..., 0]
        mse = np.square(recon - target).reshape(stop - start, -1).mean(axis=1)
        rows.append({"clip_id": row["clip_id"], "domain": row["domain"],
                     "label": row["label"], "speed": int(row["speed"]),
                     "condition": row.get("condition", "native"),
                     "score": float(mse.mean())})
    return pd.DataFrame(rows)


def validation_threshold(scores: pd.DataFrame) -> float:
    if not (scores["label"] == "normal").all():
        raise ValueError("Validation scores must be normal clips")
    return float(np.percentile(scores["score"], PERCENTILE))


def alarm_metrics(scores: pd.DataFrame, threshold: float) -> dict:
    labels = (scores["label"] == "anomaly").astype(int)
    alarms = scores["score"] >= threshold
    out = {"threshold": threshold}
    for domain in ("source", "target"):
        mask = scores["domain"] == domain
        lab, alarm = labels[mask], alarms[mask]
        out[f"recall_{domain}"] = float(alarm[lab == 1].mean())
        out[f"fpr_{domain}"] = float(alarm[lab == 0].mean())
    tp = int((alarms & (labels == 1)).sum())
    fp = int((alarms & (labels == 0)).sum())
    fn = int((~alarms & (labels == 1)).sum())
    out["f1_pooled"] = float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0
    return out


def metrics_for(scores: pd.DataFrame, threshold: float | None = None) -> dict:
    labels = (scores["label"] == "anomaly").astype(int)
    result = evaluate_fan(labels, scores["score"], scores["domain"])
    if threshold is not None:
        result.update(alarm_metrics(scores, threshold))
    return result


def evaluate_run(model, run_dir: Path, out_dir: Path, conditions=CONDITIONS) -> pd.DataFrame:
    """Score every condition for one model; write per-clip CSVs and a summary."""
    reconstruct = keras_reconstructor(model)
    threshold = None
    frames = []
    all_scores = {}
    for condition in conditions:
        patches, index = load_condition(condition, "test")
        scores = clip_scores(reconstruct, patches, index)
        frames.append(scores)
        all_scores[condition] = scores
    # One threshold from clean validation, reused across noise conditions.
    val_patches, val_index = load_condition("native", "validation")
    val_scores = clip_scores(reconstruct, val_patches, val_index)
    threshold = validation_threshold(val_scores)

    rows = []
    for condition, scores in all_scores.items():
        metrics = metrics_for(scores, threshold)
        rows.append({"condition": condition, **metrics})
        out_dir.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out_dir / f"{run_dir.name}_{condition}.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / f"{run_dir.name}_metrics.csv", index=False)
    return summary
