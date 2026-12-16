"""Replay the stored M1 seed-11 scores. Requires Pillow and ffmpeg, no raw audio."""

import csv
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results/raw/scores"
OUT = ROOT / "demo/machineear_demo.mp4"
FPS = 12
W, H = 1280, 720
BG, SURFACE, LINE = "#091113", "#112125", "#30474a"
TEXT, MUTED = "#f2f7f5", "#afc3c6"
GREEN, ORANGE, BLUE = "#89f4d3", "#ffab80", "#96caff"


def read(suffix):
    with (SCORES / f"M1_seed11_{suffix}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def inputs():
    thresholds = {float(row["threshold"]) for row in read("metrics")
                  if row["condition"] in ("native", "p0")}
    if len(thresholds) != 1:
        raise ValueError("Expected a shared clean validation threshold")
    threshold = thresholds.pop()
    conditions = []
    for suffix in ("native", "p0"):
        rows = read(suffix)
        data = {row["clip_id"]: (row["label"], float(row["score"])) for row in rows}
        if (len(rows) != 200 or len(data) != 200
                or any(row["condition"] != suffix for row in rows)
                or any(not math.isfinite(v) for _, v in data.values())
                or any(sum(label == group for label, _ in data.values()) != 100
                       for group in ("normal", "anomaly"))):
            raise ValueError(f"Invalid test data for {suffix}")
        conditions.append(data)
    clean, noisy = conditions
    if {k: v[0] for k, v in clean.items()} != {k: v[0] for k, v in noisy.items()}:
        raise ValueError("Missing clip or conflicting label")
    return threshold, [(k, clean[k][0], clean[k][1], noisy[k][1]) for k in sorted(clean)]


@lru_cache(None)
def font(size, bold):
    for name in ("Arial Bold.ttf" if bold else "Arial.ttf",
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
                 "arialbd.ttf" if bold else "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans")


def draw_page(n, threshold, rows):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    def text(x, y, value, size, color=TEXT, bold=False, limit=1140):
        while d.textlength(value, font=font(size, bold)) > limit:
            size -= 1
        d.text((x, y), value, font=font(size, bold), fill=color, anchor="lt")

    def line(y):
        d.line((64, y, 1216, y), LINE, width=2)

    for i, h in enumerate([9, 20, 34, 15, 26, 10]):
        d.rounded_rectangle((65+i*7, 58-h/2, 68+i*7, 58+h/2), 1, GREEN)
    text(123, 44, "MachineEar", 30, bold=True)
    text(814, 50, "M1   /   FP32     ·     SEED 11     ·     SCORE REPLAY", 16, GREEN, True, 400)
    line(101)
    line(639)
    text(64, 666, "DCASE 2026 Fan    /    CS4085    /    Effat University    /    Group 3", 19, MUTED)
    text(1142, 666, f"0{n+1} / 05", 18, GREEN, True)
    if n == 0:
        text(64, 171, "Can M1 hear a faulty fan?", 73, bold=True)
        text(67, 283, "We scored the same 200 recordings twice, first with no added noise", 31, MUTED)
        text(67, 327, "and then with background noise as loud as the fan (0 dB).", 31, MUTED)
        for x, number, label in [(67, "100", "Healthy fans"), (442, "100", "Faulty fans"),
                                 (811, f"{threshold:.3f}", "Alarm threshold")]:
            text(x, 448, number, 58, GREEN, True)
            text(x, 530, label, 25)
    elif n in (1, 2):
        group = "normal" if n == 1 else "anomaly"
        clip, _, clean, noisy = next(row for row in rows if row[1] == group)
        text(64, 146, "A healthy fan" if n == 1 else "A faulty fan", 54, bold=True)
        text(66, 219, clip, 21, MUTED)
        for x, title, score in [(64, "Original recording", clean), (653, "With noise at 0 dB", noisy)]:
            alarm = score >= threshold
            correct = alarm == (group == "anomaly")
            color = GREEN if correct else ORANGE
            outcome = ("Fault detected" if correct else "False alarm") if alarm else (
                "Correct rejection" if correct else "Missed fault")
            d.rounded_rectangle((x, 274, x+563, 529), radius=17, fill=SURFACE)
            text(x+30, 306, title, 25, MUTED)
            text(x+30, 361, f"{score:.3f}", 62, bold=True)
            text(x+30, 457, outcome, 30, color, True)
        text(65, 571, f"M1 raises an alarm when the reconstruction score reaches {threshold:.3f}.", 26)
    else:
        noisy = n == 4
        text(64, 140, "All 200 clips at 0 dB" if noisy else "All 200 original clips", 49, bold=True)
        text(65, 210, "Each square represents one recording. A colored square means M1 raised an alarm.", 23, MUTED)
        counts = []
        for j, (label, color, caption) in enumerate([("normal", ORANGE, "false alarms"),
                                                   ("anomaly", GREEN, "faults detected")]):
            alarms = [row[3 if noisy else 2] >= threshold for row in rows if row[1] == label]
            counts.append(sum(alarms))
            x = 65 + j*590
            text(x, 278, "Healthy fans" if not j else "Faulty fans", 25, bold=True)
            for k, alarm in enumerate(alarms):
                xx, yy = x + k%20*26, 330 + k//20*26
                d.rounded_rectangle((xx, yy, xx+19, yy+19), 4, color if alarm else LINE)
            text(x, 487, f"{sum(alarms)} / 100 {caption}", 29, color, True)
        fp, tp = counts
        accuracy = (100 - fp + tp)/200
        conclusion = ("Every healthy fan triggered a false alarm." if fp == 100
                      else f"M1 missed {100-tp} of the 100 faults.")
        text(65, 564, f"Accuracy was {accuracy:.1%}.  {conclusion}", 29, bold=True)
    return im


def frames():
    threshold, rows = inputs()
    for n, seconds in enumerate((5, 5, 5, 6, 7)):
        page = draw_page(n, threshold, rows)
        for k in range(seconds*FPS):
            frame = page.copy()
            x = round((n + (k+1)/(seconds*FPS)) * W/5)
            ImageDraw.Draw(frame).rectangle((0, 714, x-1, 719), GREEN)
            yield frame


def main():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("Install ffmpeg with libx264 and add it to PATH.")
    OUT.parent.mkdir(exist_ok=True)
    cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", str(OUT)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for image in frames():
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("Video encoding failed")
    print(OUT)


if __name__ == "__main__":
    main()
