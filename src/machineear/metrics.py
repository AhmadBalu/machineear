"""Clip scores and DCASE 2026 Fan development metrics."""

import numpy as np
from sklearn.metrics import roc_auc_score

from .settings import SETTINGS

MAX_FPR = SETTINGS["evaluation"]["max_fpr"]


def clip_score(patches: np.ndarray, reconstruction: np.ndarray) -> float:
    """Compute the mean of the per-patch reconstruction MSEs."""
    patches = np.asarray(patches, dtype=np.float64)
    reconstruction = np.asarray(reconstruction, dtype=np.float64)
    if (patches.shape != reconstruction.shape or patches.ndim < 2 or not patches.size
            or not np.isfinite(patches).all() or not np.isfinite(reconstruction).all()):
        raise ValueError("Expected matching, finite, nonempty arrays with a patch axis")
    error = np.square(patches - reconstruction).reshape(len(patches), -1)
    patch_mse = error.mean(axis=1)
    return float(patch_mse.sum() / len(patch_mse))


def evaluate_fan(labels, scores, domains) -> dict[str, float]:
    """Score one Fan test set, model seed, and noise condition."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    domains = np.asarray(domains)
    if (labels.ndim != 1 or labels.shape != scores.shape or labels.shape != domains.shape
            or not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all()
            or set(domains) != {"source", "target"} or set(labels) != {0, 1}):
        raise ValueError("Expected aligned binary labels, finite scores, and both domains")
    results = {
        "auroc_pooled": float(roc_auc_score(labels, scores)),
        "pauc": float(roc_auc_score(labels, scores, max_fpr=MAX_FPR)),
    }
    for domain in ("source", "target"):
        # The 2026 AUROC uses this domain's normals and all section anomalies.
        mask = (domains == domain) | (labels == 1)
        if not np.any(labels[mask] == 0):
            raise ValueError(f"Expected normal test clips in the {domain} domain")
        results[f"auroc_{domain}"] = float(roc_auc_score(labels[mask], scores[mask]))
    return results
