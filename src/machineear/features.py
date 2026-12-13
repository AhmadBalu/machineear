"""Baseline-compatible log-Mel features, patches, and training-only scaling."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import librosa
import numpy as np
from sklearn.preprocessing import StandardScaler

from .audio import FAN_ROOT, FAN_SAMPLE_RATE, NEAR_CHANNEL, OUTPUT_ROOT, load_near_channel
from .settings import SETTINGS

MEL_OPTIONS = SETTINGS["mel"]
PATCH_FRAMES = SETTINGS["patch"]["frames"]
PATCH_STRIDE = SETTINGS["patch"]["stride"]
LOG_FLOOR = SETTINGS["log_floor"]
CONFIG = {
    "channel": NEAR_CHANNEL, "sample_rate": FAN_SAMPLE_RATE, "mel": MEL_OPTIONS,
    "patch_frames": PATCH_FRAMES, "patch_stride": PATCH_STRIDE,
    "log": "(20 / power) * log10(max(mel_power, float64_epsilon))",
    "log_floor": LOG_FLOOR, "librosa": librosa.__version__,
}
FEATURE_CONFIG = json.dumps(CONFIG, sort_keys=True)


def log_mel(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Compute baseline log-Mel energies shaped (128, time)."""
    if sample_rate != FAN_SAMPLE_RATE:
        raise ValueError(f"Expected {FAN_SAMPLE_RATE} Hz Fan audio, got {sample_rate}")
    mel = librosa.feature.melspectrogram(
        y=np.asarray(samples, dtype=np.float32), sr=sample_rate, **MEL_OPTIONS,
    )
    return (20.0 / MEL_OPTIONS["power"]) * np.log10(np.maximum(mel, LOG_FLOOR))


def make_patches(log_mel_values: np.ndarray) -> np.ndarray:
    """Return (patches, 5, 128) in the baseline's time-major order."""
    if log_mel_values.ndim != 2 or log_mel_values.shape[0] != MEL_OPTIONS["n_mels"]:
        raise ValueError("Expected a (128, time) log-Mel array")
    if log_mel_values.shape[1] < PATCH_FRAMES:
        return np.empty((0, PATCH_FRAMES, MEL_OPTIONS["n_mels"]), dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(
        log_mel_values.T, PATCH_FRAMES, axis=0,
    )
    return np.ascontiguousarray(windows[::PATCH_STRIDE].swapaxes(1, 2))


def cached_log_mel(wav_path: Path, cache_dir: Path) -> np.ndarray:
    """Reuse cached energies when the source WAV and feature settings match."""
    stat = wav_path.stat()
    cache_input = (FEATURE_CONFIG, str(wav_path.resolve()), stat.st_size, stat.st_mtime_ns)
    key = hashlib.sha256(json.dumps(cache_input).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.npy"
    if path.is_file():
        return np.load(path, allow_pickle=False)
    values = log_mel(*load_near_channel(wav_path))
    with NamedTemporaryFile(dir=cache_dir, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.save(stream, values, allow_pickle=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return values


def fit_scaler(manifest: Path, fan_root: Path, cache_dir: Path, output: Path) -> int:
    """Fit one mean and scale per Mel bin, counting each training frame once."""
    data = manifest.read_bytes()
    rows = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    fit_rows = [row for row in rows if row["split"] == SETTINGS["scaler"]["fit_split"]]
    if not fit_rows or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Split manifest must contain unique WAVs and training rows")
    scaler = StandardScaler()
    for row in fit_rows:
        relative_path = Path(row["path"])
        if (row["label"] != "normal" or relative_path.parts != ("train", row["clip_id"])
                or "_train_normal_" not in relative_path.name):
            raise ValueError(f"Training row is not from the native normal train set: {row}")
        values = cached_log_mel(fan_root / relative_path, cache_dir)
        scaler.partial_fit(values.T)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(
                stream, mean=scaler.mean_, scale=scaler.scale_,
                n_frames=scaler.n_samples_seen_, n_clips=len(fit_rows),
                feature_config=FEATURE_CONFIG,
                split_sha256=hashlib.sha256(data).hexdigest(),
            )
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return len(fit_rows)


def scaled_patches(log_mel_values: np.ndarray, scaler_path: Path | None = None) -> np.ndarray:
    """Apply saved Mel-bin scaling when requested, then build patches."""
    if scaler_path is not None:
        with np.load(scaler_path, allow_pickle=False) as scaler:
            if scaler["feature_config"].item() != FEATURE_CONFIG:
                raise ValueError("Scaler and feature settings do not match")
            log_mel_values = (
                (log_mel_values - scaler["mean"][:, None]) / scaler["scale"][:, None]
            ).astype(np.float32)
    return make_patches(log_mel_values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fan-root", type=Path, default=FAN_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=OUTPUT_ROOT / "feature_cache")
    parser.add_argument("--manifest", type=Path, help="Split CSV from machineear.split")
    parser.add_argument("--scaler", type=Path, default=OUTPUT_ROOT / "scaler.npz")
    args = parser.parse_args()
    paths = sorted(args.fan_root.glob("*/*.wav"))
    if not paths:
        parser.error(f"No Fan WAVs found under {args.fan_root}")
    for path in paths:
        values = cached_log_mel(path, args.cache_dir)
    print(f"Cached {len(paths)} clips in {args.cache_dir}")
    print(f"Example: log-Mel {values.shape}, patches {make_patches(values).shape}")
    if args.manifest is not None:
        count = fit_scaler(args.manifest, args.fan_root, args.cache_dir, args.scaler)
        print(f"Fitted {args.scaler} on {count} training-normal clips")


if __name__ == "__main__":
    main()
