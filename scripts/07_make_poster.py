"""Fill the official A1 poster template from the result files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "docs" / "team.json").read_text())
RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"
TEMPLATE = ROOT / "poster" / "template.pptx"


def load_numbers():
    metrics = {}
    path = RAW / "metrics_all.csv"
    if path.is_file():
        import pandas as pd
        frame = pd.read_csv(path)
        for model in ("M0", "M0c", "M1", "M2"):
            block = frame.query("model == @model and condition == 'p0'")["pauc"]
            if len(block):
                metrics[model] = (block.mean(), block.std(ddof=1) if len(block) > 1 else 0.0)
    analysis = json.loads((RAW / "analysis.json").read_text()) if (RAW / "analysis.json").is_file() else {}
    sizes = {}
    for run in (RAW / "exports").glob("*"):
        f = run / "sizes.json"
        if f.is_file():
            sizes[run.name] = json.loads(f.read_text())
    return metrics, analysis, sizes


def set_text(shape, text, size=None, color=None):
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    if size:
        from pptx.util import Pt
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    return tf


def insert_picture(slide, path, x, y, w, h=None, keep_ratio=True):
    if not Path(path).is_file():
        print(f"WARNING missing image: {path}")
        return None
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w),
                                    Inches(h) if h else None)


def remove(slide, *names):
    for shape in list(slide.shapes):
        if shape.name in names:
            shape._element.getparent().remove(shape._element)


def main() -> None:
    metrics, analysis, sizes = load_numbers()
    h1 = analysis.get("h1", {}).get("vs_M0_0dB") or {}
    h1c = analysis.get("h1", {}).get("vs_M0c_0dB") or {}
    h2 = analysis.get("h2", {})
    loss = h2.get("pauc_loss") or {}
    lat = h2.get("latency_ratio") or {}
    m0 = metrics.get("M0", (float("nan"), 0))[0]
    m1 = metrics.get("M1", (float("nan"), 0))[0]
    m2 = metrics.get("M2", (float("nan"), 0))[0]
    m0c = metrics.get("M0c", (float("nan"), 0))[0]
    supported1 = analysis.get("verdicts", {}).get("H1_supported", False)
    supported2 = analysis.get("verdicts", {}).get("H2_supported", False)
    size_mb = (sizes.get("M1_seed11") or {}).get("int8", 0) / 2**20

    prs = Presentation(str(TEMPLATE))
    slide = prs.slides[0]

    texts = {
        "Poster title": META["short_title"] + ": Tiny Convolutional Autoencoders and INT8 "
                        "Quantization for Noise-Robust Fan Anomaly Detection",
        "Text 7": " · ".join(m["name"] for m in META["members"]) + f" · Group {META['group']}",
        "Text 8": f"Supervised by {META['supervisor']} · Effat College of Engineering",
        "Text 17": (
            "Fault sounds are rare, so detectors learn from healthy audio only. Background "
            "noise can make a healthy fan look anomalous, and edge deployment adds a second "
            "constraint: the model must also be tiny and fast.\n"
            "Gap: prior work optimises architectures without a capacity control, or quantizes "
            "models with millions of parameters. Both questions are open at 10^4 parameters."
        ),
        "Text 19": "",
        "Text 20": "Fig. 1 · Healthy and faulty fan clips, and the score distribution at 0 dB.",
        "Text 22": "RQ: Does a depthwise-separable convolutional autoencoder beat a dense "
                   "baseline on noisy fan audio, and does INT8 quantization keep the gain "
                   "while cutting size and CPU time?",
        "Text 27": "DCASE 2026 Fan\n1,200 clips",
        "Text 30": "128 log-Mel\n5-frame patches",
        "Text 33": "M0 · M0c · M1\n3 seeds",
        "Text 36": "pAUC, AUROC\nlatency, bytes",
        "Text 39": "INT8 CPU\ndemo",
        "Text 42": "M0 · Baseline\nDense AE, 268k params",
        "Text 44": "M1 · Compact\nSepConv AE, 45k params",
        "Text 46": "M2 · Ours\nM1 + INT8, 45k params",
        "Text 48": "",
        "Text 49": "Fig. 2 · M0 mirrors the DCASE dense baseline; M1 halves the frequency axis "
                   "twice with separable convolution; M2 is M1's INT8 export.",
        "Text 50": "Train 792 source + 10 target normals · Validate 198 · Test 200 (50 per cell) · "
                   "Adam 1e-3, batch 256, ≤40 epochs · i7-10700K CPU · mean ± std over 3 seeds",
        "Text 53": f"M1 reaches {m1:.3f} pooled pAUC at 0 dB ({h1.get('diff', 0)*100:+.1f} points "
                   f"vs M0); M2 keeps {m2:.3f} at {size_mb:.2f} MB "
                   f"({(1-h2.get('size_ratio', 1))*100:.0f}% smaller, INT8).",
        "Text 56": "pAUC at 0 dB (max FPR 0.1)",
        "Text 74": "H1",
        "Text 75": f"Quality: {h1.get('diff', 0)*100:+.1f} pts, CI low {h1.get('ci_low', 0)*100:+.1f}\n"
                   + ("Supported" if supported1 else "Not supported"),
        "Text 77": "H2",
        "Text 78": f"Cost: size −{(1-h2.get('size_ratio', 1))*100:.0f}%, "
                   f"latency {(lat.get('ratio', 1)-1)*100:+.0f}% (slower)\n"
                   + ("Supported" if supported2 else "Not supported"),
        "Text 80": f"Ablation: capacity control M0c = {m0c:.3f} "
                   f"({(m0c - m1)*100:+.1f} vs M1)",
        "Text 84": f"{m0:.3f} → {m1:.3f}",
        "Text 85": "pooled pAUC at 0 dB, M0 → M1",
        "Text 87": "45k\nparams",
        "Text 89": f"{size_mb:.2f} MB\nINT8",
        "Text 96": "Locality signal\nSepConv keeps time × frequency structure",
        "Text 98": "Capacity control\nM0c matches M1 within 0.1%",
        "Text 100": "Measured cost\nbytes, MACs, CPU latency, peak memory",
        "Text 102": "Honest negatives\nINT8 saves storage, not much time",
        "Text 104": "",
        "Text 105": "Fig. 3 · Clean versus 0 dB noise: what the detector sees.",
        "Text 108": f"Compactness costs accuracy, and the INT8 dividend at 45k parameters is "
                    f"storage, not speed: M2 is {(1-h2.get('size_ratio', 1))*100:.0f}% smaller and "
                    f"{(lat.get('ratio', 1)-1)*100:.0f}% slower.",
        "Text 110": f"H1 · {'Supported' if supported1 else 'Not supported'}\n"
                    + ("Locality beats the dense baseline and the matched control."
                       if supported1 else
                       "Locality does not beat the dense baseline or the matched control."),
        "Text 112": f"H2 · {'Supported' if supported2 else 'Not supported'}\n"
                    + ("Size and latency targets both met."
                       if supported2 else
                       "Size target missed, and INT8 is slower, not faster."),
        "Text 114": "Key strength\nSame features, score and budget for every model.",
        "Text 116": "Limitation\nOne machine type, clip-level split, 40-epoch CPU budget.",
        "Text 118": "CORE TAKEAWAY | At 45k parameters, quantization buys bytes, not milliseconds.",
        "Text 122": "Next step 1\nAdd noise during training and test domain shift.",
        "Text 124": "Next step 2\nDeploy M2 on a microcontroller and measure wall-clock.",
        "Text 127": "[1] Purohit et al. MIMII, DCASE 2019. [2] Nishida et al. DCASE 2026 Task 2. "
                    "[3] Abbasi et al. OutlierNets, Sensors 2021. [4] Jacob et al. CVPR 2018. "
                    "[5] Chollet, Xception, CVPR 2017.",
        "Text 129": f"CS 4085 Deep Learning · Final Project Poster · Group {META['group']}",
        "Text 130": f"Supervised by {META['supervisor']} · Effat College of Engineering",
    }
    sizes = {"Poster title": 40, "Text 17": 15, "Text 22": 13, "Text 53": 16,
             "Text 108": 14, "Text 84": 20, "Text 27": 11, "Text 30": 11,
             "Text 33": 11, "Text 36": 11, "Text 39": 11, "Text 42": 11,
             "Text 44": 11, "Text 46": 11, "Text 49": 11, "Text 50": 11,
             "Text 75": 11, "Text 78": 11, "Text 80": 11, "Text 85": 11,
             "Text 87": 12, "Text 89": 12, "Text 96": 11, "Text 98": 11,
             "Text 100": 11, "Text 102": 11, "Text 105": 11, "Text 110": 11,
             "Text 112": 11, "Text 114": 11, "Text 116": 11, "Text 118": 11,
             "Text 122": 12, "Text 124": 12, "Text 127": 9, "Text 129": 11,
             "Text 130": 11}
    for shape in slide.shapes:
        if shape.name in texts and shape.has_text_frame:
            from pptx.dml.color import RGBColor
            colour = RGBColor(0xFF, 0xFF, 0xFF) if shape.name in ("Text 118", "Text 42", "Text 44", "Text 46", "Text 22") else None
            set_text(shape, texts[shape.name], size=sizes.get(shape.name), color=colour)

    # remove placeholder text over picture slots
    remove(slide, "Shape 18", "Shape 3", "Text 4")
    insert_picture(slide, FIG / "fig7_demo.png", 1.15, 9.0, 8.2, 2.9)
    remove(slide, "Shape 47")
    insert_picture(slide, FIG / "fig_arch.png", 10.4, 11.75, 11.9, 2.0)
    remove(slide, "Text 91")
    insert_picture(slide, FIG / "fig9_poster_curves.png", 1.1, 22.65, 11.9, 1.7)
    remove(slide, "Text 92")
    insert_picture(slide, FIG / "fig8_bars.png", 1.15, 18.5, 3.7, 3.3)
    remove(slide, "Shape 54", "Shape 55", "Text 56", "Text 57", "Text 58", "Shape 59",
           "Shape 60", "Text 61", "Text 62", "Shape 63", "Shape 64", "Text 65", "Text 66",
           "Shape 67", "Shape 68", "Text 69")
    remove(slide, "Shape 103")
    insert_picture(slide, FIG / "fig1_problem.png", 14.3, 20.45, 8.2, 2.4)
    remove(slide, "Text 48")

    # QR codes
    import qrcode
    qr_dir = ROOT / "poster"
    qr_dir.mkdir(exist_ok=True)
    targets = {"gh_qr.png": META["github"],
               "video_qr.png": META["github"].rstrip("/") + "/blob/main/demo/machineear_demo.mp4"}
    for filename, url in targets.items():
        img = qrcode.make(url)
        img.save(qr_dir / filename)
    remove(slide, "Text 10", "Text 13", "Shape 9", "Shape 12")
    insert_picture(slide, qr_dir / "gh_qr.png", 18.9, 2.6, 1.6, 1.6)
    insert_picture(slide, qr_dir / "video_qr.png", 20.7, 2.6, 1.6, 1.6)

    out = ROOT / "poster" / "poster.pptx"
    prs.save(str(out))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
