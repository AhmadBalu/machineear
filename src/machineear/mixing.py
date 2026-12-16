"""Build paired SNR manifests and mix Fan near-channel clips with external noise."""

import argparse
import csv
from dataclasses import dataclass
from math import gcd
from pathlib import Path
import random

import numpy as np
from scipy.signal import resample_poly

from .audio import FAN_FORMAT, FAN_ROOT, FAN_SAMPLE_RATE, OUTPUT_ROOT, REPO_ROOT, load_near_channel
from .paths import NOISE_ROOT
from .settings import SETTINGS
from .split import fan_index

SNR_LEVELS = tuple(SETTINGS["noise"]["snr_db"])
MANIFEST_COLUMNS = ("clip_id", "noise_file", "snr_db", "offset_seconds")


@dataclass(frozen=True)
class Mix:
    waveform: np.ndarray
    reference: np.ndarray
    noise: np.ndarray


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def mix_waveforms(
    reference: np.ndarray, noise: np.ndarray, snr_db: float, offset_samples: int = 0,
) -> Mix:
    """Crop or wrap noise, scale to SNR, and use one gain to avoid clipping."""
    reference = np.asarray(reference, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if any(samples.ndim != 1 or not samples.size or not np.isfinite(samples).all()
           for samples in (reference, noise)):
        raise ValueError("Expected finite, nonempty mono reference and noise")
    if offset_samples < 0 or snr_db not in SNR_LEVELS:
        raise ValueError(f"Expected a nonnegative offset and SNR in {SNR_LEVELS}")
    positions = np.arange(reference.size) + (offset_samples % noise.size)
    cropped = noise.take(positions, mode="wrap")
    reference_rms, noise_rms = rms(reference), rms(cropped)
    if reference_rms == 0 or noise_rms == 0:
        raise ValueError("Cannot set SNR for silent audio")
    scaled_noise = cropped * (reference_rms / (noise_rms * 10 ** (snr_db / 20)))
    mixture = reference + scaled_noise
    gain = 1 / max(1, np.max(np.abs(mixture)))
    return Mix(mixture * gain, reference * gain, scaled_noise * gain)


def read_noise(noise_file: Path, sample_rate: int) -> np.ndarray:
    import soundfile as sf

    samples, noise_rate = sf.read(noise_file, dtype="float64", always_2d=True)
    mono = samples.mean(axis=1)
    if noise_rate != sample_rate:
        divisor = gcd(sample_rate, noise_rate)
        mono = resample_poly(mono, sample_rate // divisor, noise_rate // divisor)
    return mono


def mix_file(fan_wav: Path, noise_file: Path, snr_db: float, offset_seconds: float) -> Mix:
    if not np.isfinite(offset_seconds) or offset_seconds < 0:
        raise ValueError("Expected a finite nonnegative offset in seconds")
    samples, sample_rate = load_near_channel(fan_wav)
    return mix_waveforms(
        samples, read_noise(noise_file, sample_rate), snr_db,
        round(offset_seconds * sample_rate),
    )


def build_manifest(fan_root: Path, noise_dir: Path, output: Path, seed: int) -> int:
    """Choose one noise file and offset per test clip and reuse both across SNRs."""
    import soundfile as sf

    noise_dir = noise_dir.resolve()
    source_manifest = noise_dir / "noise_manifest_source.csv"
    if source_manifest.is_file():
        with source_manifest.open(encoding="utf-8-sig", newline="") as stream:
            noise_paths = sorted({(noise_dir / row["file"]).resolve() for row in csv.DictReader(stream)})
        if any(not path.is_relative_to(noise_dir) or not path.is_file() for path in noise_paths):
            raise ValueError(f"Invalid path in {source_manifest}")
    else:
        noise_paths = sorted(
            path for path in noise_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".wav", ".flac"}
        )
    if not noise_paths:
        raise ValueError(f"No WAV or FLAC noise files found under {noise_dir}")
    noise_lengths = {}
    for path in noise_paths:
        info = sf.info(path)
        if info.frames <= 0:
            raise ValueError(f"Empty noise file: {path}")
        noise_lengths[path] = (info.frames * FAN_SAMPLE_RATE + info.samplerate - 1) // info.samplerate
    rng = random.Random(seed)
    rows = []
    for clip in fan_index(fan_root):
        if clip.partition != "test":
            continue
        noise_path = rng.choice(noise_paths)
        count = noise_lengths[noise_path]
        # mix_waveforms wraps, so any start offset is valid; a random circular
        # shift gives each clip a different noise segment while keeping the
        # same noise file and offset across SNRs.
        offset = rng.randint(0, count - 1) / FAN_SAMPLE_RATE
        for snr in SNR_LEVELS:
            rows.append((clip.clip_id, noise_path.relative_to(noise_dir).as_posix(), snr, offset))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(rows)
    return len(rows)


def manifest_mixes(manifest: Path, fan_root: Path, noise_dir: Path):
    """Yield (clip_id, SNR, mixture) from the shared CSV."""
    test_wavs = {clip.clip_id: fan_root / clip.path for clip in fan_index(fan_root)
                 if clip.partition == "test"}
    noise_dir = noise_dir.resolve()
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or []) != MANIFEST_COLUMNS:
            raise ValueError(f"Expected manifest columns {MANIFEST_COLUMNS}")
        for row in reader:
            clip_id = row["clip_id"]
            snr_db = int(row["snr_db"])
            noise_path = (noise_dir / row["noise_file"]).resolve()
            if clip_id not in test_wavs or not noise_path.is_relative_to(noise_dir):
                raise ValueError(f"Invalid clip or noise path in manifest: {row}")
            if (clip_id, snr_db) in seen:
                raise ValueError(f"Duplicate mixture for {clip_id} at {snr_db} dB")
            seen.add((clip_id, snr_db))
            mix = mix_file(test_wavs[clip_id], noise_path, snr_db, float(row["offset_seconds"]))
            yield clip_id, snr_db, mix


def main() -> None:
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("manifest", "render"))
    parser.add_argument("--noise-dir", type=Path, required=True)
    parser.add_argument("--fan-root", type=Path, default=FAN_ROOT)
    parser.add_argument("--manifest", type=Path, default=OUTPUT_ROOT / "mixture_manifest.csv")
    parser.add_argument("--seed", type=int, default=SETTINGS["noise"]["seed"])
    parser.add_argument("--render-dir", type=Path, default=REPO_ROOT / "data/mixtures")
    args = parser.parse_args()
    if args.action == "manifest":
        count = build_manifest(args.fan_root, args.noise_dir, args.manifest, args.seed)
        print(f"Wrote {count} rows to {args.manifest}")
        return
    args.render_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for clip_id, snr_db, mix in manifest_mixes(args.manifest, args.fan_root, args.noise_dir):
        path = args.render_dir / f"{Path(clip_id).stem}_snr{snr_db:+d}.wav"
        sf.write(path, mix.waveform, FAN_SAMPLE_RATE, subtype="FLOAT")
        count += 1
    print(f"Wrote {count} WAVs to {args.render_dir}")


if __name__ == "__main__":
    main()
