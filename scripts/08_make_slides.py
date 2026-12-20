"""Build the 12-15 minute presentation deck (PPTX) from the result files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "docs" / "team.json").read_text())
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

NAVY = RGBColor(0x1F, 0x3B, 0x57)
RED = RGBColor(0xC0, 0x50, 0x4D)
GREY = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)


def add_slide(prs, title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(1, 0, 0, W, Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(12.2), Inches(0.7))
    p = box.text_frame.paragraphs[0]
    run = p.add_run(); run.text = title
    run.font.size = Pt(28); run.font.bold = True; run.font.color.rgb = WHITE
    if subtitle:
        sub = slide.shapes.add_textbox(Inches(0.6), Inches(1.05), Inches(12.1), Inches(0.5))
        r = sub.text_frame.paragraphs[0].add_run(); r.text = subtitle
        r.font.size = Pt(14); r.font.italic = True; r.font.color.rgb = GREY
    foot = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(12.2), Inches(0.3))
    fr = foot.text_frame.paragraphs[0].add_run()
    fr.text = f"MachineEar · CS4085 · Group {META['group']} · Effat University"
    fr.font.size = Pt(9); fr.font.color.rgb = GREY
    return slide


def bullets(slide, items, x=0.65, y=1.55, w=6.2, h=5.2, size=17):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ""; p.space_after = Pt(8)
        if isinstance(item, tuple):
            head, rest = item
            r1 = p.add_run(); r1.text = head
            r1.font.bold = True; r1.font.size = Pt(size); r1.font.color.rgb = NAVY
            r2 = p.add_run(); r2.text = rest
            r2.font.size = Pt(size); r2.font.color.rgb = GREY
        else:
            r = p.add_run(); r.text = item
            r.font.size = Pt(size); r.font.color.rgb = GREY
    return box


def picture(slide, name, x, y, w=None, h=None):
    path = FIG / name
    if path.is_file():
        slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                 Inches(w) if w else None, Inches(h) if h else None)


def table_slide(slide, csv_name, x, y, w, h):
    path = TABLES / csv_name
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    rows, cols = frame.shape
    shape = slide.shapes.add_table(rows + 1, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    for j, name in enumerate(frame.columns):
        cell = table.cell(0, j); cell.text = str(name)
        for para in cell.text_frame.paragraphs:
            for run in para.runs:
                run.font.size = Pt(11); run.font.bold = True
    for i in range(rows):
        for j in range(cols):
            table.cell(i + 1, j).text = str(frame.iloc[i, j])
            for para in table.cell(i + 1, j).text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(10)
    return frame


def main() -> None:
    metrics = pd.read_csv(RAW / "metrics_all.csv") if (RAW / "metrics_all.csv").is_file() else pd.DataFrame()
    analysis = json.loads((RAW / "analysis.json").read_text()) if (RAW / "analysis.json").is_file() else {}
    h1 = analysis.get("h1", {}).get("vs_M0_0dB") or {}
    h1c = analysis.get("h1", {}).get("vs_M0c_0dB") or {}
    h2 = analysis.get("h2", {})
    lat = h2.get("latency_ratio") or {}
    verdicts = analysis.get("verdicts", {})

    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # 1. Title
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    t = slide.shapes.add_textbox(Inches(0.9), Inches(1.6), Inches(11.5), Inches(2.2))
    r = t.text_frame.paragraphs[0].add_run(); r.text = "MachineEar"
    r.font.size = Pt(54); r.font.bold = True; r.font.color.rgb = WHITE
    p2 = t.text_frame.add_paragraph()
    r2 = p2.add_run()
    r2.text = ("Tiny convolutional autoencoders and INT8 quantization\n"
               "for noise-robust fan anomaly detection")
    r2.font.size = Pt(24); r2.font.color.rgb = RGBColor(0xDD, 0xE6, 0xEF)
    names = slide.shapes.add_textbox(Inches(0.9), Inches(5.0), Inches(11.5), Inches(1.4))
    rr = names.text_frame.paragraphs[0].add_run()
    rr.text = " · ".join(m["name"] for m in META["members"])
    rr.font.size = Pt(17); rr.font.color.rgb = WHITE
    p3 = names.text_frame.add_paragraph()
    r3 = p3.add_run()
    r3.text = (f"Group {META['group']} · CS4085 Deep Learning · Fall 2026\n"
               f"Supervisor: {META['supervisor']} · Effat College of Engineering\n"
               f"{META['github']}")
    r3.font.size = Pt(13); r3.font.color.rgb = RGBColor(0xCC, 0xD6, 0xE0)

    # 2. Motivation
    slide = add_slide(prs, "Why this problem", "Learning from healthy audio, on cheap hardware")
    bullets(slide, [
        ("Unsupervised ASD: ", "train on normal sound only, score reconstruction error."),
        ("Noise breaks it: ", "a healthy fan under noise can look faulty."),
        ("Edge constraint: ", "the detector must fit and run on a sensor or gateway."),
        ("Gap: ", "architecture gains are rarely separated from capacity, and INT8 is "
                  "usually studied at millions of parameters."),
    ], w=5.6, size=17)
    picture(slide, "fig1_problem.png", 6.3, 2.0, w=6.6)

    # 3. Research question
    slide = add_slide(prs, "Research question and hypotheses")
    bullets(slide, [
        ("RQ: ", "Does a depthwise-separable conv autoencoder improve noise-robust detection "
                 "over the published dense baseline, and does INT8 quantization keep the gain "
                 "while cutting size and CPU time?"),
        ("H1 (quality): ", "M1 beats M0 by at least 2 pAUC points at 0 dB; CI lower bound ≥ +0.02; "
                           "also above the capacity control M0c."),
        ("H2 (cost): ", "M2 is ≥60% smaller and ≥20% faster than M1, losing <1 pAUC point, "
                        "and still above M0."),
        ("Controls: ", "same features, score, optimiser budget, split and noise realisation."),
    ], w=11.9, size=19)

    # 4. Data
    slide = add_slide(prs, "Data and evaluation protocol")
    bullets(slide, [
        ("Dataset: ", "DCASE 2026 Task 2 Fan, 1,200 ten-second clips, 16 kHz. CC BY-NC-SA."),
        ("Split: ", "792 source + 10 target normals train; 198 source normals validate; "
                    "200 test clips (50 per domain × label)."),
        ("Features: ", "128 log-Mel, 5-frame patches (309 per clip), train-only scaling."),
        ("Noise: ", "DCASE 2025 Fan supplemental pool, +10/+5/0/−5 dB, same realisation "
                    "for every model."),
        ("Metrics: ", "pooled pAUC (max FPR 0.1), AUROC, recall/FPR at the 95th-percentile "
                      "validation threshold, latency, bytes, MACs."),
    ], w=11.9, size=17)

    # 5. Models
    slide = add_slide(prs, "Three models, one protocol")
    picture(slide, "fig_arch.png", 1.55, 1.45, w=10.2)
    bullets(slide, [
        ("M0: ", "dense baseline, 267,928 parameters."),
        ("M0c: ", "dense control, 44,932 parameters (within 0.1% of M1)."),
        ("M1: ", "separable-conv AE, 44,962 parameters, 507k MACs/patch."),
        ("M2: ", "M1 exported to full-INT8 TFLite; dequantized score."),
    ], y=4.55, w=11.9, size=15)

    # 6. Training
    slide = add_slide(prs, "Training and measurement setup")
    bullets(slide, [
        ("Training: ", "Adam 1e-3, batch 256, ≤40 epochs, early stopping (patience 8), "
                       "seeds 11/22/33."),
        ("Hardware: ", "Intel i7-10700K, 5 threads for M0 and M1, 3 for M0c, CPU-only TensorFlow 2.22."),
        ("Selection: ", "best validation reconstruction MSE; threshold at the 95th percentile "
                        "of validation source-normal scores."),
        ("Latency: ", "1,000 single-patch calls per export, 5 fresh interpreters, 50 warm-ups, "
                      "1 thread; end-to-end includes features."),
        ("Statistics: ", "two-level paired bootstrap, 10,000 replicates over seeds and clips."),
    ], w=11.9, size=17)

    # 7. Main results
    slide = add_slide(prs, "Main results", "Quality and cost on the 200-clip test set")
    table_slide(slide, "table2_main.csv", 0.5, 1.5, 12.3, 2.6)
    bullets(slide, [
        (f"M1 at 0 dB: ", f"{h1.get('diff', 0)*100:+.1f} pAUC points relative to M0 "
                          f"(95% CI {h1.get('ci_low', 0)*100:+.1f} to {h1.get('ci_high', 0)*100:+.1f})."),
        (f"M2: ", f"size ratio {h2.get('size_ratio', float('nan')):.2f}, "
                  f"latency ratio {lat.get('ratio', float('nan')):.2f}."),
        ("Threshold: ", "At 0 dB, all models flagged all 200 clips. The 100 false alarms reduced accuracy to 50%."),
    ], y=4.45, w=12.0, size=16)

    # 8. Noise sweep
    slide = add_slide(prs, "Noise sweep", "Detection quality as noise increases")
    picture(slide, "fig3_pauc_snr.png", 4.1, 1.45, w=5.1)
    bullets(slide, [
        ("Observation: ", "M0 led M1 by 1.9 pAUC points on clean audio and by 0.3 to 1.0 points with added noise."),
        ("Robustness: ", "All models scored near chance even at +10 dB, the mildest noise condition."),
    ], y=5.15, w=12.0, size=14)

    # 9. Trade-off
    slide = add_slide(prs, "Accuracy versus latency")
    picture(slide, "fig4_tradeoff.png", 4.1, 1.45, w=5.1)
    bullets(slide, [
        ("Trade-off: ", "M1 uses about twice the MACs of M0 despite 6× fewer parameters."),
        ("INT8: ", "M2 took 0.0528 ms per patch versus 0.0393 ms for M1 on this CPU."),
    ], y=5.15, w=12.0, size=14)

    # 10. Ablations
    slide = add_slide(prs, "Ablations: capacity and compression strength")
    table_slide(slide, "table4_capacity.csv", 0.6, 1.5, 5.9, 1.8)
    table_slide(slide, "table3_quant.csv", 6.8, 1.5, 5.9, 2.0)
    cap = h1c.get('diff', 0.0) * 100
    cap_text = (f"M0c scored {-cap:+.1f} pAUC points relative to M1. "
                f"95% CI [{-h1c['ci_high']*100:+.1f}, {-h1c['ci_low']*100:+.1f}].")
    bullets(slide, [
        ("Capacity control: ", cap_text),
        ("Compression: ", "FP16 and dynamic INT8 matched FP32 pAUC at about half the file size. Dynamic INT8 was smallest."),
    ], y=3.7, w=12.0, size=15)

    # 11. Hypotheses
    slide = add_slide(prs, "Hypothesis verdicts")
    bullets(slide, [
        ("H1 — quality: ", ("supported" if verdicts.get("H1_supported") else "not supported") +
         f". M1−M0 = {h1.get('diff', 0)*100:+.1f} points, CI [{h1.get('ci_low', 0)*100:+.1f}, "
         f"{h1.get('ci_high', 0)*100:+.1f}]."),
        ("H2 — cost: ", ("supported" if verdicts.get("H2_supported") else "not supported") +
         f". Size −{(1-h2.get('size_ratio', 1))*100:.0f}%, latency "
         f"{(lat.get('ratio', 1)-1)*100:+.0f}% (slower), pAUC change "
         f"{(h2.get('pauc_loss') or {}).get('diff', 0)*100:+.1f} points."),
    ], w=11.9, size=19)

    # 12. Error analysis
    slide = add_slide(prs, "Where the model fails")
    picture(slide, "fig5_scores.png", 0.5, 1.6, w=6.4)
    picture(slide, "fig6_speed.png", 6.9, 1.6, w=6.0)
    bullets(slide, [
        ("Scores: ", "at 0 dB the normal and anomaly score distributions overlap almost completely."),
        ("Speed: ", "M0's clean advantage sits at speed 1 (0.560 vs 0.504); speeds 2-3 differ by <0.01."),
    ], y=6.2, w=12.0, size=13)

    # 13. Conclusion
    slide = add_slide(prs, "Conclusion", "What we learned, and what we would do next")
    bullets(slide, [
        ("Finding 1: ", "At matched capacity, convolution showed no significant advantage at 0 dB."),
        ("Finding 2: ", "Full INT8 reduced file size by 33% but increased patch latency by 34%."),
        ("Limitation: ", "one machine type, clip-level split, CPU-only 40-epoch budget."),
        ("Next: ", "noise-aware training, session-level splits, on-device measurement, QAT."),
    ], w=11.9, size=19)

    # 14. Thanks
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    t = slide.shapes.add_textbox(Inches(1.2), Inches(2.6), Inches(11), Inches(1.2))
    r = t.text_frame.paragraphs[0].add_run(); r.text = "Thank you — questions?"
    r.font.size = Pt(44); r.font.bold = True; r.font.color.rgb = WHITE
    s = slide.shapes.add_textbox(Inches(1.2), Inches(4.0), Inches(11), Inches(1.4))
    rr = s.text_frame.paragraphs[0].add_run()
    rr.text = META["github"]
    rr.hyperlink.address = META["github"]
    demo = s.text_frame.add_paragraph().add_run()
    demo.text = "Watch the MachineEar demo (1:46)"
    demo.hyperlink.address = META["video"]
    demo.font.size = Pt(16)
    demo.font.color.rgb = RGBColor(0xCC, 0xD6, 0xE0)
    rr.font.size = Pt(16); rr.font.color.rgb = RGBColor(0xCC, 0xD6, 0xE0)

    out = ROOT / "slides" / "slides.pptx"
    out.parent.mkdir(exist_ok=True)
    prs.save(str(out))
    print(f"Wrote {out} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
