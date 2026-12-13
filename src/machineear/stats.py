"""Paired stratified bootstrap, seed aggregation and result tables."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MAX_FPR = 0.1
N_BOOT = 10_000


def _strata(df: pd.DataFrame) -> list[np.ndarray]:
    groups = []
    for (domain, label), block in df.groupby(["domain", "label"]):
        groups.append(block["score"].to_numpy())
    return groups


def _draw(rng, groups):
    out = []
    for values in groups:
        idx = rng.integers(0, len(values), len(values))
        out.append(values[idx])
    return np.concatenate(out)


def _labels(df: pd.DataFrame) -> np.ndarray:
    return (df["label"] == "anomaly").astype(int).to_numpy()


def pauc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores, max_fpr=MAX_FPR))


def bootstrap_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, *, n: int = N_BOOT,
                   seed: int = 20261213) -> dict:
    """Paired clip bootstrap of pAUC(A) - pAUC(B); a and b share clip order."""
    if list(df_a["clip_id"]) != list(df_b["clip_id"]):
        raise ValueError("Paired bootstrap needs aligned clip order")
    rng = np.random.default_rng(seed)
    groups_a, groups_b = _strata(df_a), _strata(df_b)
    labels = _labels(df_a)
    block_sizes = [len(g) for g in groups_a]
    boundaries = np.cumsum([0] + block_sizes)
    diffs = []
    point = pauc(labels, df_a["score"].to_numpy()) - pauc(labels, df_b["score"].to_numpy())
    for _ in range(n):
        a, b, lab = [], [], []
        for i, (ga, gb) in enumerate(zip(groups_a, groups_b)):
            idx = rng.integers(0, len(ga), len(ga))
            a.append(ga[idx]); b.append(gb[idx])
            lab.append(labels[boundaries[i]:boundaries[i + 1]][idx])
        diffs.append(pauc(np.concatenate(lab), np.concatenate(a))
                     - pauc(np.concatenate(lab), np.concatenate(b)))
    diffs = np.asarray(diffs)
    return {"diff": float(point), "mean": float(diffs.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)),
            "p_nonpositive": float((diffs <= 0).mean()), "n": n}


def bootstrap_multiseed(dict_a: dict[int, pd.DataFrame], dict_b: dict[int, pd.DataFrame],
                        *, n: int = N_BOOT, seed: int = 20261213) -> dict:
    """Two-level bootstrap: resample seeds, then clips within strata."""
    common = sorted(set(dict_a) & set(dict_b))
    if not common:
        raise ValueError("No shared seeds")
    rng = np.random.default_rng(seed)
    prepared = {}
    for s in common:
        da, db = dict_a[s], dict_b[s]
        if list(da["clip_id"]) != list(db["clip_id"]):
            raise ValueError(f"Seed {s} is not clip-aligned")
        prepared[s] = (_strata(da), _strata(db), _labels(da),
                       np.cumsum([0] + [len(g) for g in _strata(da)]))
    point = np.mean([pauc(_labels(dict_a[s]), dict_a[s]["score"].to_numpy())
                     - pauc(_labels(dict_b[s]), dict_b[s]["score"].to_numpy()) for s in common])
    diffs = []
    for _ in range(n):
        seeds = rng.choice(common, size=len(common), replace=True)
        acc = []
        for s in seeds:
            ga_all, gb_all, labels, bounds = prepared[s]
            a, b, lab = [], [], []
            for i, (ga, gb) in enumerate(zip(ga_all, gb_all)):
                idx = rng.integers(0, len(ga), len(ga))
                a.append(ga[idx]); b.append(gb[idx])
                lab.append(labels[bounds[i]:bounds[i + 1]][idx])
            acc.append(pauc(np.concatenate(lab), np.concatenate(a))
                       - pauc(np.concatenate(lab), np.concatenate(b)))
        diffs.append(np.mean(acc))
    diffs = np.asarray(diffs)
    return {"diff": float(point), "mean": float(diffs.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)),
            "p_nonpositive": float((diffs <= 0).mean()), "n": n, "seeds": common}


def bootstrap_ratio(a: np.ndarray, b: np.ndarray, *, n: int = N_BOOT,
                    seed: int = 20261213) -> dict:
    """Paired bootstrap of the median ratio median(a)/median(b)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Latency samples must be paired")
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n):
        idx = rng.integers(0, len(a), len(a))
        ratios.append(np.median(a[idx]) / np.median(b[idx]))
    ratios = np.asarray(ratios)
    return {"ratio": float(np.median(a) / np.median(b)),
            "ci_low": float(np.percentile(ratios, 2.5)),
            "ci_high": float(np.percentile(ratios, 97.5)), "n": n}


def mean_std(values: list[float]) -> str:
    arr = np.asarray(values, dtype=float)
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}" if len(arr) > 1 else f"{arr[0]:.4f}"


def load_scores(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.sort_values("clip_id").reset_index(drop=True)


def table_tex(rows: list[list[str]], header: list[str], caption: str, label: str,
              path, colspec: str | None = None, wide: bool = False) -> None:
    cols = colspec or ("l" + "c" * (len(header) - 1))
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    lines = [f"\\begin{{{env}}}[t]", r"\centering"] + ([r"\small"] if wide else []) + [
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\resizebox{{{width}}}{{!}}{{%",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}}", f"\\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n")
