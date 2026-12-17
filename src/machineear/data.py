"""Deterministic patch caches for training, validation and noisy test conditions.

The cache stores scaled (N, 5, 128) float32 patches per split/condition in one
memory-mapped array, plus an index CSV with clip metadata. Noise mixtures follow
``machineear.mixing``'s manifest, so every condition uses the same noise file
and offset for a given clip across SNR levels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audio import FAN_ROOT, OUTPUT_ROOT
from .features import FEATURE_CONFIG, cached_log_mel, scaled_patches
from .mixing import MANIFEST_COLUMNS, NOISE_ROOT, mix_file
from .settings import SETTINGS

CACHE_ROOT = OUTPUT_ROOT / "patch_cache"
CONDITIONS = ("native", "p10", "p5", "p0", "m5")
FILE_STEM = {"native": "test_native", "p10": "test_p10", "p5": "test_p5",
             "p0": "test_p0", "m5": "test_m5"}
PATCH_SHAPE = (5, 128)


def load_split(split_path: Path | None = None) -> pd.DataFrame:
    path = split_path or OUTPUT_ROOT / SETTINGS["split"]["manifest"]
    clips = pd.read_csv(path, keep_default_na=False)
    if clips["clip_id"].duplicated().any() or len(clips) != 1200:
        raise ValueError(f"Unexpected split manifest: {path}")
    return clips


def load_manifest(path: Path | None = None) -> pd.DataFrame:
    path = path or OUTPUT_ROOT / "mixture_manifest.csv"
    manifest = pd.read_csv(path, keep_default_na=False)
    if tuple(manifest.columns) != MANIFEST_COLUMNS:
        raise ValueError(f"Unexpected mixture manifest columns: {path}")
    return manifest


def _scaled(wav: Path, cache_dir: Path, scaler: Path) -> np.ndarray:
    mel = cached_log_mel(wav, cache_dir)
    return scaled_patches(mel, scaler)


def _write_group(stem: str, frames: list[tuple[dict, np.ndarray]]) -> pd.DataFrame:
    """Concatenate per-clip patches into one ``.npy`` and return the index."""
    total = sum(len(p) for _, p in frames)
    mem = np.lib.format.open_memmap(CACHE_ROOT / f"{stem}.npy", mode="w+",
                                    dtype=np.float32, shape=(total, *PATCH_SHAPE))
    rows, offset = [], 0
    for meta, patches in frames:
        mem[offset:offset + len(patches)] = patches
        rows.append({**meta, "start": offset, "n_patches": len(patches)})
        offset += len(patches)
    mem.flush()
    del mem
    index = pd.DataFrame(rows)
    index.to_csv(CACHE_ROOT / f"{stem}_index.csv", index=False)
    return index


def build_cache(*, force: bool = False) -> dict:
    """Create every cache file; safe to re-run (skips existing files)."""
    from .features import log_mel

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    clips = load_split()
    scaler = OUTPUT_ROOT / SETTINGS["scaler"]["file"]
    feature_cache = OUTPUT_ROOT / "feature_cache"

    manifest = load_manifest()
    noise_dir = NOISE_ROOT.resolve()
    mix_lookup = {}
    for _, row in manifest.iterrows():
        mix_lookup[(row["clip_id"], int(row["snr_db"]))] = (row["noise_file"], row["offset_seconds"])

    meta_path = CACHE_ROOT / "meta.json"
    meta = {
        "feature_config_sha": hashlib.sha256(FEATURE_CONFIG.encode()).hexdigest(),
        "split_sha": hashlib.sha256((OUTPUT_ROOT / SETTINGS["split"]["manifest"]).read_bytes()).hexdigest(),
        "scaler_sha": hashlib.sha256(scaler.read_bytes()).hexdigest(),
        "noise_sha": hashlib.sha256((OUTPUT_ROOT / "mixture_manifest.csv").read_bytes()).hexdigest(),
        "conditions": list(CONDITIONS),
    }
    if meta_path.is_file() and not force:
        if json.loads(meta_path.read_text()) != meta:
            raise ValueError("Cache inputs changed. Re-run 00_prepare_data.py with --force-cache")
    else:
        force = True
        meta_path.unlink(missing_ok=True)

    def cached(stem: str) -> bool:
        return (CACHE_ROOT / f"{stem}.npy").is_file() and (CACHE_ROOT / f"{stem}_index.csv").is_file()

    report = {}

    if force or not cached("train"):
        rows = []
        for _, clip in clips.query("split == 'train'").iterrows():
            rows.append((dict(clip_id=clip["clip_id"], split="train", domain=clip["domain"],
                              label=clip["label"], speed=int(clip["speed"]),
                              condition="native"),
                         _scaled(FAN_ROOT / clip["path"], feature_cache, scaler)))
        report["train"] = len(_write_group("train", rows))
        print(f"train: {report['train']} clips", flush=True)

    if force or not cached("validation"):
        rows = []
        for _, clip in clips.query("split == 'validation'").iterrows():
            rows.append((dict(clip_id=clip["clip_id"], split="validation", domain=clip["domain"],
                              label=clip["label"], speed=int(clip["speed"]),
                              condition="native"),
                         _scaled(FAN_ROOT / clip["path"], feature_cache, scaler)))
        report["validation"] = len(_write_group("validation", rows))
        print(f"validation: {report['validation']} clips", flush=True)

    test = clips.query("split == 'test'")
    for condition in CONDITIONS:
        stem = FILE_STEM[condition]
        if not force and cached(stem):
            continue
        rows = []
        for _, clip in test.iterrows():
            wav = FAN_ROOT / clip["path"]
            if condition == "native":
                patches = _scaled(wav, feature_cache, scaler)
            else:
                snr = {"p10": 10, "p5": 5, "p0": 0, "m5": -5}[condition]
                noise_file, offset = mix_lookup[(clip["clip_id"], snr)]
                mix = mix_file(wav, noise_dir / noise_file, snr, float(offset))
                patches = scaled_patches(log_mel(mix.waveform, 16000), scaler)
            rows.append((dict(clip_id=clip["clip_id"], split="test", domain=clip["domain"],
                              label=clip["label"], speed=int(clip["speed"]),
                              condition=condition),
                         patches))
        report[condition] = len(_write_group(stem, rows))
        print(f"{condition}: {report[condition]} clips", flush=True)
    if force:
        temporary = meta_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(meta, indent=2))
        temporary.replace(meta_path)
    return report


def load_condition(condition: str = "native", split: str = "test") -> tuple[np.ndarray, pd.DataFrame]:
    """Return (memmapped patches, aligned index) for a cached split/condition."""
    if not (CACHE_ROOT / "meta.json").is_file():
        raise RuntimeError("Run 00_prepare_data.py to finish building the patch cache")
    stem = {"test": FILE_STEM[condition], "train": "train", "validation": "validation"}[split]
    patches = np.load(CACHE_ROOT / f"{stem}.npy", mmap_mode="r")
    index = pd.read_csv(CACHE_ROOT / f"{stem}_index.csv")
    if len(index) == 0 or int(index["n_patches"].sum()) != len(patches):
        raise ValueError(f"Corrupt cache for {stem}")
    return patches, index


def clip_slices(index: pd.DataFrame):
    """Yield (row, start, stop) clip slices in index order."""
    for _, row in index.iterrows():
        start = int(row["start"])
        yield row, start, start + int(row["n_patches"])
