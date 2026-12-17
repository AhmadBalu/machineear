"""Derive the browser demo from seed 11 exports, test WAVs and Fan noise only."""
import argparse
import base64
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from machineear.audio import load_near_channel
from machineear.evaluate import tflite_reconstructor
from machineear.features import log_mel, make_patches
from machineear.mixing import mix_waveforms
from machineear.paths import FAN_ROOT, NOISE_ROOT

RAW = ROOT / "results/raw"
DEST = ROOT / "docs/demo"
EXPORTS = RAW / "exports/M1_seed11"
PREFIX = "section_00_source_test_"
CLIPS = [PREFIX + name + ".wav" for name in
         ("normal_0000_spd_2", "anomaly_0002_spd_1", "anomaly_0000_spd_1")]


def enc(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def operators(path):
    engine = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    engine.allocate_tensors()
    tensors = {t["index"]: t for t in engine.get_tensor_details()}
    ops = []
    for layer in engine._get_ops_details():
        if layer["op_name"] not in {"DEPTHWISE_CONV_2D", "CONV_2D", "FULLY_CONNECTED"}:
            continue
        i, w, b = map(int, layer["inputs"])
        out = int(layer["outputs"][0])
        weights = engine.get_tensor(w)
        ops.append(dict(op=layer["op_name"], shape=weights.shape, weights=enc(weights),
                        bias=enc(engine.get_tensor(b)),
                        scales=tensors[w]["quantization_parameters"]["scales"].tolist(),
                        input=tensors[i]["quantization"], output=tensors[out]["quantization"]))
    if len(ops) != 11:
        raise ValueError("The dashboard expects the original M1 architecture")
    return ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=FAN_ROOT / "test")
    parser.add_argument("--noise", type=Path, default=NOISE_ROOT / "fan")
    parser.add_argument("--scaler", type=Path, default=ROOT / "splits/scaler_provisional_clip.npz")
    args = parser.parse_args()
    rng = random.Random(11)
    pool = sorted(args.noise.glob("section_00_noise*.wav"))
    tests = sorted(args.test.glob("section_00_*_test_*.wav"))
    if len(pool) != 100 or len(tests) != 200:
        raise ValueError("Use the complete 2025 Fan noise pool and 2026 Fan test folder")
    # Repeat the original sorted seed-11 assignments, including non-selected files.
    mixes = {p.name: (rng.choice(pool), rng.randrange(160000)) for p in tests}
    exports = {m: EXPORTS / (m+".tflite") for m in ("fp32", "int8")}
    predictors = {m: tflite_reconstructor(p.read_bytes()) for m, p in exports.items()}
    data = {"models": {m: operators(p) for m, p in exports.items()}, "examples": []}
    with np.load(args.scaler) as sc:
        mean, scale = sc["mean"], sc["scale"]
    for clip in CLIPS:
        noise_path, offset = mixes[clip]
        noise, sr = sf.read(noise_path)
        clean, rate = load_near_channel(args.test / clip)
        assert sr == rate == 16000 and noise.shape == clean.shape == (160000,)
        for cond, sig in [("native", clean), ("p0", mix_waveforms(clean, noise, 0, offset).waveform)]:
            mel = log_mel(sig, rate)
            x = ((mel-mean[:, None])/scale[:, None]).astype("<f4")
            patches = make_patches(x)
            assert patches.shape == (309, 5, 128)
            for mode, predict in predictors.items():
                score = float(np.square(predict(patches)-patches).mean())
                with (RAW / "quant_scores" / f"M1_seed11_{mode}_{cond}.csv").open() as f:
                    ref = float(next(r["score"] for r in csv.DictReader(f) if r["clip_id"] == clip))
                print(clip, cond, mode, score, "reference", ref)
                if abs(score-ref) > 1e-4 or round(score, 3) != round(ref, 3):
                    raise ValueError("Score mismatch. Check the scaler, audio and export versions.")
            # Short playback excerpts only. Inference uses all 10 seconds.
            excerpt = sig[:64000].copy()
            fade = np.linspace(0, 1, 800)
            excerpt[:800] *= fade
            excerpt[-800:] *= fade[::-1]
            data["examples"].append(dict(
                file=clip, condition=cond, noise=noise_path.name if cond=="p0" else None,
                offset=offset if cond=="p0" else None, features=enc(x.T),
                peaks=enc(np.abs(sig).reshape(500,-1).max(1).astype("<f4")),
                mel=enc(((mel.T.clip(-42,0)+42)*255/42).astype("uint8")),
                audio=enc(np.rint(excerpt*32767).astype("<i2"))))
    DEST.mkdir(exist_ok=True)
    (DEST/"samples.js").write_text("globalThis.MACHINEEAR="+json.dumps(data, separators=(",",":"))+";\n")


if __name__ == "__main__":
    main()
