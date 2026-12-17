"""Generate both numerical poster panels from saved predictions and Table 2."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1] / "results"
FIG = BASE / "figures"
INK, GREY, TEAL, RED = "#17243a", "#4d617a", "#007988", "#aa4124"


def font(size, bold=False):
    for name in ("Arial Bold.ttf" if bold else "Arial.ttf",
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
                 "arialbd.ttf" if bold else "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def examples():
    prefix = BASE / "raw" / "scores"
    metrics = read(prefix / "M1_seed11_metrics.csv")
    threshold = float(next(r["threshold"] for r in metrics if r["condition"] == "p0"))
    paired = [{r["clip_id"]: r for r in read(prefix / f"M1_seed11_{c}.csv")}
              for c in ("native", "p0")]
    clean, noisy = paired
    if clean.keys() != noisy.keys() or len(clean) != 200:
        raise ValueError("Expected 200 paired clips")
    img = Image.new("RGB", (1980, 700), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 32), "M1 alarm decisions", font=font(64, True), fill=INK)
    d.text((1935, 45), f"Threshold  {threshold:.3f}", font=font(48, True), fill=TEAL, anchor="rt")
    for x, label in [(46, "Test clip"), (610, "Original score"), (1280, "Score at 0 dB")]:
        d.text((x, 163), label, font=font(48, True), fill=GREY)
    for j, (group, title) in enumerate([("normal", "Healthy fan"), ("anomaly", "Faulty fan")]):
        y = 248 + j * 160
        key = next(k for k in sorted(clean) if clean[k]["label"] == group)
        d.rectangle((18, y, 1960, y+147), fill="#f2f6fa")
        d.text((45, y+42), title, font=font(54, True), fill=INK)
        for x, data in zip([610, 1280], paired):
            score = float(data[key]["score"])
            alarm = score >= threshold
            right = alarm == (group == "anomaly")
            outcome = ("Detected" if right else "False alarm") if alarm else (
                "No alarm" if right else "Missed fault")
            d.text((x, y+46), f"{score:.3f}   {outcome}", font=font(48, True),
                   fill=TEAL if right else RED)
    count = sum(float(r["score"]) >= threshold for r in noisy.values())
    d.text((45, 611), f"At 0 dB, {count} of 200 clips triggered an alarm.", font=font(49), fill=INK)
    img.save(FIG / "fig7_demo.png")


def quality():
    rows = read(BASE / "tables/table2_main.csv")
    stats = [tuple(map(float, r["pAUC 0 dB"].split("±"))) for r in rows]
    lo = min(0.47, min(m-s for m, s in stats)-0.004)
    hi = max(0.51, max(m+s for m, s in stats)+0.004)
    def x(value):
        return round(164 + 850*(value-lo)/(hi-lo))
    img = Image.new("RGB", (1100, 980), "white")
    d = ImageDraw.Draw(img)
    d.text((38, 40), "Detection at 0 dB", font=font(65, True), fill=INK)
    d.text((40, 140), "Mean pAUC ± 1 SD across three seeds", font=font(46), fill=GREY)
    for value in (0.47, 0.48, 0.49, 0.50, 0.51):
        d.line((x(value), 240, x(value), 775), fill=GREY if value == 0.5 else "#d8e1ec", width=4)
        d.text((x(value), 801), f"{value:.2f}", font=font(44), fill=GREY, anchor="mt")
    for i, (row, (mean, sd)) in enumerate(zip(rows, stats)):
        y = 300 + 137*i
        color = ["#233b60", "#536782", TEAL, "#713bb7"][i]
        d.text((30, y), row["Model"].split()[0], font=font(48, True), fill=INK, anchor="lm")
        d.line((x(mean-sd), y, x(mean+sd), y), fill=color, width=8)
        for end in [mean-sd, mean+sd]:
            d.line((x(end), y-20, x(end), y+20), fill=color, width=7)
        d.ellipse((x(mean)-17, y-17, x(mean)+17, y+17), fill=color)
    d.text((40, 894), "Chance level = 0.50", font=font(45, True), fill=INK)
    img.save(FIG / "fig8_bars.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    examples()
    quality()


if __name__ == "__main__":
    main()
