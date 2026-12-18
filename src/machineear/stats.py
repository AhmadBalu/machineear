"""Paired stratified bootstrap, seed aggregation and result tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MAX_FPR = 0.1
N_BOOT = 10_000


def _paired_rows(a, b):
    """Use positional indices for all three arrays, even on interleaved frames."""
    keys = ["clip_id", "domain", "label"]
    if (a.empty or a[keys].isna().any().any() or a.clip_id.duplicated().any()
            or set(a.label) != {"normal", "anomaly"}
            or not a[keys].reset_index(drop=True).equals(b[keys].reset_index(drop=True))):
        raise ValueError("Expected unique aligned clip IDs with matching domains and labels")
    groups = tuple(a.groupby(["domain", "label"], observed=True).indices.values())
    return groups, _labels(a), a.score.to_numpy(), b.score.to_numpy()


def _paired_draw(rng, groups, labels, a, b):
    rows = np.concatenate([group[rng.integers(0, len(group), len(group))]
                           for group in groups])
    return pauc(labels[rows], a[rows]) - pauc(labels[rows], b[rows])


def _labels(df: pd.DataFrame) -> np.ndarray:
    return (df["label"] == "anomaly").astype(int).to_numpy()


def pauc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores, max_fpr=MAX_FPR))


def bootstrap_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, *, n: int = N_BOOT,
                   seed: int = 20261213) -> dict:
    """Paired clip bootstrap of pAUC(A) - pAUC(B); a and b share clip order."""
    rows = _paired_rows(df_a, df_b)
    rng = np.random.default_rng(seed)
    _, labels, a, b = rows
    point = pauc(labels, a) - pauc(labels, b)
    diffs = [_paired_draw(rng, *rows) for _ in range(n)]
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
    prepared = {s: _paired_rows(dict_a[s], dict_b[s]) for s in common}
    point = np.mean([pauc(labels, a) - pauc(labels, b)
                     for _, labels, a, b in prepared.values()])
    diffs = []
    for _ in range(n):
        seeds = rng.choice(common, size=len(common), replace=True)
        diffs.append(np.mean([_paired_draw(rng, *prepared[s]) for s in seeds]))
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
    # CSVs keep the Unicode sign; LaTeX gets a math-mode one that every engine accepts.
    path.write_text("\n".join(lines).replace("±", r"$\pm$") + "\n", encoding="utf-8")
