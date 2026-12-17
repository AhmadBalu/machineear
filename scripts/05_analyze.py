"""Build every paper table, the hypothesis tests and the error analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from machineear.stats import (bootstrap_multiseed, bootstrap_ratio, load_scores,
                              mean_std, pauc, table_tex)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
MODEL_LABEL = {"M0": "M0 dense baseline", "M0c": "M0c capacity control",
               "M1": "M1 conv AE (FP32)", "M2": "M2 int8 (M1 + PTQ)"}


def run_records():
    records = {}
    for run_dir in sorted((RAW / "runs").iterdir()):
        if (run_dir / "run.json").is_file():
            records[run_dir.name] = json.loads((run_dir / "run.json").read_text())
    return records


def model_families(records):
    fam = {}
    for name, rec in records.items():
        base = rec["base_model"]
        family = base if base in ("M0", "M0c") or rec.get("channels") == 16 else name
        fam.setdefault(family, {})[rec["seed"]] = name
    return fam


def seed_scores(run_name: str, condition: str):
    path = RAW / "scores" / f"{run_name}_{condition}.csv"
    return load_scores(path) if path.is_file() else None


def add_accuracy(frame):
    cols = ["recall_source", "recall_target", "fpr_source", "fpr_target"]
    if all(c in frame for c in cols):
        tp = (frame["recall_source"] + frame["recall_target"]) * 50
        tn = ((1 - frame["fpr_source"]) + (1 - frame["fpr_target"])) * 50
        frame["acc_pooled"] = (tp + tn) / 200
    return frame


def keras_metrics(names):
    rows = []
    for family, seeds in names.items():
        for seed, run_name in sorted(seeds.items()):
            path = RAW / "scores" / f"{run_name}_metrics.csv"
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            for condition in ("native", "p10", "p5", "p0", "m5"):
                block = frame.query("condition == @condition")
                if len(block):
                    rows.append({"model": family, "seed": seed, "run": run_name,
                                 "condition": condition, **block.iloc[0].to_dict()})
    return add_accuracy(pd.DataFrame(rows))


def aggregate(metrics: pd.DataFrame, value="pauc"):
    if metrics.empty:
        return pd.DataFrame()
    grouped = metrics.groupby(["model", "condition"])[value]
    out = grouped.agg(["mean", "std", "count"]).reset_index()
    out["formatted"] = out.apply(
        lambda r: "—" if r["count"] == 0 else
        (f"{r['mean']:.4f} ± {r['std']:.4f}" if r["count"] > 1 else f"{r['mean']:.4f}"), axis=1)
    return out


def paired_bootstrap(fam_a, fam_b, condition, label=""):
    a, b = {}, {}
    for seed in sorted(set(fam_a) & set(fam_b)):
        fa, fb = seed_scores(fam_a[seed], condition), seed_scores(fam_b[seed], condition)
        if fa is None or fb is None:
            continue
        b[seed] = fb.set_index("clip_id").loc[fa["clip_id"]].reset_index()
        a[seed] = fa
    if not a:
        return None
    result = bootstrap_multiseed(a, b)
    result.update(label=label, condition=condition)
    return result


def latency_tables():
    path = RAW / "latency" / "latency.csv"
    if not path.is_file():
        return {}, {}
    lat = pd.read_csv(path)
    by_run = {run: {r["mode"]: r.to_dict() for _, r in block.iterrows()}
              for run, block in lat.groupby("run")}
    return by_run, lat


def representative(names):
    """First (lowest-seed) run of each family, for sizes and latency."""
    rep = {}
    for family, seeds in names.items():
        if seeds:
            rep[family] = seeds[min(seeds)]
    return rep


def _pts(value):
    return f"{value*100:+.1f}"


def _ci(block):
    return f"{block['ci_low']*100:+.1f}, {block['ci_high']*100:+.1f}"


def write_macros(analysis, metrics):
    h1 = analysis["h1"].get("vs_M0_0dB") or {}
    h1c = analysis["h1"].get("vs_M0c_0dB") or {}
    h2 = analysis["h2"]
    loss = h2.get("pauc_loss") or {}
    vsm0 = h2.get("vs_M0") or {}
    lat = h2.get("latency_ratio") or {}
    values = {
        "HoneDiffPts": _pts(h1.get("diff", float("nan"))),
        "HoneCI": _ci(h1) if h1 else "n/a",
        "HoneDiff": _pts(h1.get("diff", float("nan"))),
        "HoneLo": _pts(h1.get("ci_low", float("nan"))),
        "HoneHi": _pts(h1.get("ci_high", float("nan"))),
        "HoneCDiff": _pts(h1c.get("diff", float("nan"))),
        "HoneCLo": _pts(h1c.get("ci_low", float("nan"))),
        "HoneCHi": _pts(h1c.get("ci_high", float("nan"))),
        "HoneCleanDiff": _pts((analysis["h1"].get("vs_M0_clean") or {}).get("diff", float("nan"))),
        "HoneCleanLo": _pts((analysis["h1"].get("vs_M0_clean") or {}).get("ci_low", float("nan"))),
        "HoneCleanHi": _pts((analysis["h1"].get("vs_M0_clean") or {}).get("ci_high", float("nan"))),
        "HoneCleanAbs": f"{abs((analysis['h1'].get('vs_M0_clean') or {}).get('diff', float('nan')))*100:.1f}",
        "HoneCAbs": f"{abs(h1c.get('diff', float('nan')))*100:.1f}",
        "HonePZeroAbs": f"{abs(h1.get('diff', float('nan')))*100:.1f}",
        "HoneVerdict": "supported" if analysis["verdicts"]["H1_supported"] else "not supported",
        "HTwoDiff": _pts(loss.get("diff", float("nan"))),
        "HTwoLo": _pts(loss.get("ci_low", float("nan"))),
        "HTwoHi": _pts(loss.get("ci_high", float("nan"))),
        "HTwoMDiff": _pts(vsm0.get("diff", float("nan"))),
        "HTwoMLo": _pts(vsm0.get("ci_low", float("nan"))),
        "HTwoMHi": _pts(vsm0.get("ci_high", float("nan"))),
        "HTwoVerdict": "supported" if analysis["verdicts"]["H2_supported"] else "not supported",
        "HtwoSizePct": f"{(1 - h2['size_ratio'])*100:.0f}" if h2.get("size_ratio") else "n/a",
        "ErrorText": "",
        "ConclusionText": "",
        "HtwoLatPct": f"{(lat['ratio'] - 1)*-100:.0f}" if lat else "n/a",
        "HtwoLatSlow": f"{(lat['ratio'] - 1)*100:.0f}" if lat else "n/a",
        "HtwoLossPts": f"{abs(loss.get('diff', float('nan')))*100:.1f}",
        "HTwoSizeRatio": f"{h2['size_ratio']:.3f}" if h2.get("size_ratio") else "n/a",
        "HTwoLatRatio": f"{lat['ratio']:.3f}" if lat else "n/a",
        "HTwoLatLo": f"{lat['ci_low']:.3f}" if lat else "n/a",
        "HTwoLatHi": f"{lat['ci_high']:.3f}" if lat else "n/a",
    }
    if not metrics.empty:
        for model, prefix in (("M0", "MZero"), ("M1", "MOne"), ("M2", "MTwo")):
            block = metrics.query("model == @model and condition == 'native'")
            for col, suffix in (("auroc_source", "SrcAUROC"), ("auroc_target", "TgtAUROC")):
                values[prefix + suffix] = f"{block[col].mean():.4f}" if len(block) else "n/a"
            block = metrics.query("model == @model and condition == 'p0'")
            values[prefix + "SrcPZero"] = f"{block['auroc_source'].mean():.4f}" if len(block) else "n/a"
    if not metrics.empty:
        for model, macro in (("M0", "MZeroPZero"), ("M1", "MOnePZero"), ("M2", "MTwoPZero"),
                             ("M0c", "MZeroCPZero")):
            block = metrics.query("model == @model and condition == 'p0'")["pauc"]
            values[macro] = f"{block.mean():.4f}" if len(block) else "n/a"
        for model, macro in (("M0", "MZeroClean"), ("M1", "MOneClean"), ("M2", "MTwoClean"),
                             ("M0c", "MZeroCClean")):
            block = metrics.query("model == @model and condition == 'native'")["pauc"]
            values[macro] = f"{block.mean():.4f}" if len(block) else "n/a"
    lines = ["% Generated by scripts/05_analyze.py -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]
    target = ROOT / "paper" / "results_macros.tex"
    target.write_text("\n".join(lines) + "\n")
    print(f"Wrote {target}")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    records = run_records()
    names = model_families(records)
    rep = representative(names)
    by_run, _ = latency_tables()

    metrics = keras_metrics(names)
    metrics.to_csv(RAW / "metrics_all.csv", index=False)
    aggregate(metrics).to_csv(TABLES / "pauc_by_condition.csv", index=False)

    quant_summary = RAW / "quant_scores" / "summary.csv"
    quant = pd.read_csv(quant_summary) if quant_summary.is_file() else pd.DataFrame()
    if not quant.empty:
        seed_of = {run: seed for fam in names.values() for seed, run in fam.items()}
        quant["seed"] = quant["run"].map(seed_of)
        quant = add_accuracy(quant)
        quant.to_csv(RAW / "metrics_quant.csv", index=False)
    m2_metrics = quant.query("mode == 'int8'") if not quant.empty else pd.DataFrame()
    if not m2_metrics.empty:
        m2 = m2_metrics.assign(model="M2").drop(columns=["model_y"], errors="ignore")
        m2["model"] = "M2"
        metrics = pd.concat([metrics.query("model != 'M2'"), m2], ignore_index=True)
        metrics.to_csv(RAW / "metrics_all.csv", index=False)

    sizes, lat = {}, {}
    for family, run in rep.items():
        sizes_path = RAW / "exports" / run / "sizes.json"
        if sizes_path.is_file():
            sizes[family] = json.loads(sizes_path.read_text())
        if run in by_run and "fp32" in by_run[run]:
            lat[family] = by_run[run]["fp32"]
    if "M1" in rep and rep["M1"] in by_run:
        run = rep["M1"]
        sizes["M2"] = sizes.get("M1", {})
        lat["M2"] = by_run[run].get("int8")
        lat["_M1_modes"] = by_run[run]
        if "M2" not in sizes:
            sizes["M2"] = json.loads((RAW / "exports" / run / "sizes.json").read_text())

    # ---- Table 2: main comparison
    rows = []
    for model in ("M0", "M0c", "M1", "M2"):
        block = metrics.query("model == @model")
        if block.empty:
            continue
        source_model = "M1" if model == "M2" else model
        rec = records.get(rep.get(source_model, ""), {})
        params = rec.get("params", {}).get("trainable")
        size_bytes = (sizes.get(model) or {}).get("int8" if model == "M2" else "fp32")
        lat_row = lat.get(model) or {}
        rows.append([
            MODEL_LABEL[model],
            f"{params/1e3:.1f}" if params else "—",
            f"{size_bytes/2**20:.3f}" if size_bytes else "—",
            mean_std(block.query("condition == 'native'")["pauc"].tolist()),
            mean_std(block.query("condition == 'p0'")["pauc"].tolist()),
            mean_std(block.query("condition == 'p0'")["auroc_pooled"].tolist()),
            mean_std(block.query("condition == 'p0'")["f1_pooled"].tolist())
            if "f1_pooled" in block else "—",
            mean_std(block.query("condition == 'p0'")["acc_pooled"].tolist())
            if "acc_pooled" in block else "—",
            f"{lat_row.get('median_ms', float('nan')):.4f}" if lat_row else "—",
            f"{lat_row.get('e2e_median_ms', float('nan')):.1f}" if lat_row else "—",
        ])
    header = ["Model", "Params (k)", "Size (MiB)", "pAUC clean", "pAUC 0 dB",
              "AUROC 0 dB", "F1 0 dB", "Acc 0 dB", "Lat. (ms)", "E2E (ms)"]
    pd.DataFrame(rows, columns=header).to_csv(TABLES / "table2_main.csv", index=False)
    table_tex(rows, header,
              "Quality and cost on the Fan test set. pAUC, AUROC, F1 and accuracy are mean ± sample standard "
              "deviation over three training seeds; size is the exported TFLite file (FP32, or INT8 for M2); latency is the median single-patch, single-thread CPU invocation.",
              "tab:main", TABLES / "table2_main.tex", colspec="lccccccccc", wide=True)

    # ---- Table 3: quantization strength
    rows = []
    for mode, label in (("fp32", "FP32"), ("fp16", "FP16"),
                        ("dynamic", "Dynamic INT8"), ("int8", "Full INT8")):
        block = quant.query("model == 'M1' and mode == @mode and condition == 'p0'") if not quant.empty else pd.DataFrame()
        if block.empty:
            continue
        lat_row = (lat.get("_M1_modes") or {}).get(mode, {})
        rows.append([label, mean_std(block["pauc"].tolist()),
                     f"{block['bytes'].iloc[0]/2**20:.3f}",
                     f"{lat_row.get('median_ms', float('nan')):.4f}"])
    header = ["Export", "pAUC at 0 dB", "Size (MiB)", "Latency (ms)"]
    pd.DataFrame(rows, columns=header).to_csv(TABLES / "table3_quant.csv", index=False)
    table_tex(rows, header,
              "Compression strength on M1 at 0 dB: detection quality and file size of each export "
              "(mean ± sample standard deviation over training seeds).",
              "tab:quant", TABLES / "table3_quant.tex", colspec="lccc")

    # ---- Capacity control rows for the discussion
    rows = []
    for model in ("M0", "M0c", "M1"):
        block = metrics.query("model == @model and condition == 'p0'")
        if block.empty:
            continue
        rec = records.get(rep.get(model, ""), {})
        rows.append([MODEL_LABEL[model], f"{rec.get('params', {}).get('trainable', 0)/1e3:.1f}",
                     mean_std(block["pauc"].tolist()), mean_std(block["auroc_pooled"].tolist())])
    header = ["Model", "Params (k)", "pAUC 0 dB", "AUROC 0 dB"]
    pd.DataFrame(rows, columns=header).to_csv(TABLES / "table4_capacity.csv", index=False)
    table_tex(rows, header, "Capacity control at 0 dB: locality versus parameter count.",
              "tab:capacity", TABLES / "table4_capacity.tex", colspec="lccc")

    # ---- Channel-width ablation
    rows = []
    for family, seeds in names.items():
        if family.startswith("M1ch"):
            block = metrics.query("model == @family and condition == 'p0'")
            rec = records[rep[family]]
            rows.append([rec["model"], f"{rec['params']['trainable']/1e3:.1f}",
                         mean_std(block["pauc"].tolist())])
    if rows:
        header = ["Width variant", "Params (k)", "pAUC 0 dB"]
        pd.DataFrame(rows, columns=header).to_csv(TABLES / "table5_width.csv", index=False)
        table_tex(rows, header, "Latent-width ablation at 0 dB (one seed).",
                  "tab:width", TABLES / "table5_width.tex", colspec="lcc")

    # ---- Error analysis
    err = []
    for model in ("M0", "M1"):
        for seed, run in names.get(model, {}).items():
            for condition in ("native", "p0"):
                path = RAW / "scores" / f"{run}_{condition}.csv"
                if not path.is_file():
                    continue
                frame = pd.read_csv(path)
                labels = (frame["label"] == "anomaly").astype(int)
                err.append({"model": model, "seed": seed, "condition": condition,
                            "speed": "all", "pauc": pauc(labels, frame["score"])})
                for speed in (1, 2, 3):
                    mask = frame["speed"] == speed
                    if labels[mask].nunique() == 2:
                        err.append({"model": model, "seed": seed, "condition": condition,
                                    "speed": str(speed),
                                    "pauc": pauc(labels[mask], frame["score"][mask])})
    pd.DataFrame(err).to_csv(RAW / "error_speed.csv", index=False)

    top = []
    for seed, run in names.get("M1", {}).items():
        for condition in ("native", "p0"):
            path = RAW / "scores" / f"{run}_{condition}.csv"
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            for kind, block in (("false_positive", frame.query("label == 'normal'")
                                 .sort_values("score", ascending=False).head(5)),
                                ("missed_anomaly", frame.query("label == 'anomaly'")
                                 .sort_values("score", ascending=True).head(5))):
                for r in block.itertuples():
                    top.append({"seed": seed, "condition": condition, "kind": kind,
                                "clip_id": r.clip_id, "domain": r.domain,
                                "speed": r.speed, "score": r.score})
    pd.DataFrame(top).to_csv(RAW / "error_top.csv", index=False)

    # ---- Hypotheses
    analysis = {"h1": {}, "h2": {}}
    analysis["h1"]["vs_M0_0dB"] = paired_bootstrap(names.get("M1", {}), names.get("M0", {}), "p0")
    analysis["h1"]["vs_M0_clean"] = paired_bootstrap(names.get("M1", {}), names.get("M0", {}), "native")
    analysis["h1"]["vs_M0c_0dB"] = paired_bootstrap(names.get("M1", {}), names.get("M0c", {}), "p0")

    h2 = analysis["h2"]
    if not quant.empty and not m2_metrics.empty:
        a, b, c = {}, {}, {}
        for seed, run in names.get("M1", {}).items():
            pa = RAW / "quant_scores" / f"{run}_int8_p0.csv"
            pb = RAW / "quant_scores" / f"{run}_fp32_p0.csv"
            if pa.is_file() and pb.is_file():
                a[seed], b[seed] = load_scores(pa), load_scores(pb)
        shared = sorted(set(a) & set(names.get("M0", {})))
        for seed in shared:
            path = RAW / "scores" / f"{names['M0'][seed]}_p0.csv"
            if path.is_file():
                c[seed] = load_scores(path)
        shared = sorted(set(a) & set(c))
        if a:
            h2["pauc_loss"] = bootstrap_multiseed(a, b)
        if shared:
            h2["vs_M0"] = bootstrap_multiseed({k: a[k] for k in shared}, {k: c[k] for k in shared})
        fp32_bytes = (sizes.get("M2") or {}).get("fp32")
        int8_bytes = (sizes.get("M2") or {}).get("int8")
        h2["size_ratio"] = int8_bytes / fp32_bytes if fp32_bytes else None
        for run in names.get("M1", {}).values():
            pa = RAW / "latency" / f"{run}_int8_times.npy"
            pb = RAW / "latency" / f"{run}_fp32_times.npy"
            if pa.is_file() and pb.is_file():
                h2["latency_ratio"] = bootstrap_ratio(np.load(pa), np.load(pb))
                break
        previous = RAW / "analysis.json"
        if "latency_ratio" not in h2 and previous.is_file():
            # Raw per-call timings exist only where 04_benchmark.py ran; keep its stored ratio.
            stored = json.loads(previous.read_text()).get("h2", {}).get("latency_ratio")
            if stored:
                h2["latency_ratio"] = stored
                print("Latency timings missing; reusing the stored latency ratio.")

    h1 = analysis["h1"]["vs_M0_0dB"]
    h2_ok = bool(h2.get("latency_ratio") and h2["latency_ratio"]["ci_high"] <= 0.80
                 and h2.get("size_ratio") and h2["size_ratio"] <= 0.40
                 and h2.get("pauc_loss") and h2["pauc_loss"]["ci_low"] > -0.01
                 and h2.get("vs_M0") and h2["vs_M0"]["ci_low"] > 0)
    analysis["verdicts"] = {
        "H1_supported": bool(h1 and h1["diff"] >= 0.02 and h1["ci_low"] >= 0.02),
        "H2_supported": h2_ok,
    }
    (RAW / "analysis.json").write_text(json.dumps(analysis, indent=2, default=float))
    write_macros(analysis, metrics)
    print(json.dumps(analysis["verdicts"], indent=2))
    print(json.dumps(analysis["h1"], indent=2, default=float))
    print(json.dumps(analysis["h2"], indent=2, default=float))


if __name__ == "__main__":
    main()
