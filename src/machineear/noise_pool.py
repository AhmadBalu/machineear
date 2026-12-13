"""Verify local DCASE 2025 archives and collect only noise-tagged supplemental WAVs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import random
import re
from zipfile import ZipFile

import numpy as np
from scipy.signal import correlate
import soundfile as sf

from .audio import FAN_ROOT, FAN_SAMPLE_RATE
from .paths import NOISE_ROOT
from .mixing import read_noise
from .split import fan_index

ARCHIVES = {
    "dev_bearing.zip": "b3a13693b69b477ce814db8b40783955",
    "dev_fan.zip": "61b6aae6d5ebb8cb937faa86741fbf47",
    "dev_gearbox.zip": "9542948d980fd575426f60f2a41060b8",
    "dev_slider.zip": "6c1f2d2ef0bc1a960db5938adb8425d1",
    "dev_ToyCar.zip": "16bd2069065281ea7ac0e96894f8592c",
    "dev_ToyTrain.zip": "c2524ff503bc1631ca308dc840bc5010",
    "dev_valve.zip": "5640c0dc03982107ef354fe9480c9a83",
    "eval_data_AutoTrash_train.zip": "0d89113bee9837402c609cb466c4a953",
    "eval_data_BandSealer_train.zip": "0e43610e140e34e0187b25f09d1f447b",
    "eval_data_CoffeeGrinder_train.zip": "9f39058361fde38fd5e24a52262d5977",
    "eval_data_HomeCamera_train.zip": "f81a89d772b1454af476059cb9800788",
    "eval_data_Polisher_train.zip": "09e62aea7f2a82b417e7c388c1060e92",
    "eval_data_ScrewFeeder_train.zip": "4a30f5aa52f019cac1d8653931ac4f44",
    "eval_data_ToyPet_train.zip": "0684d7185b4feea26b8479324f9c6573",
    "eval_data_ToyRCCar_train.zip": "74dc1d920983255d53b5214b0429b4d8",
}
SUPPLEMENTAL = re.compile(r"section_00_(noise|machine)_source_.*\.wav", re.IGNORECASE)
SOURCE_COLUMNS = ("file", "source_machine", "source_zip", "md5", "duration_s")


def file_md5(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def collect_noise(archives: list[Path], output: Path) -> list[dict]:
    """Write noise WAVs and provenance, with clean files counted for the report."""
    if not archives or len({path.name for path in archives}) != len(archives):
        raise ValueError("Provide one or more distinct DCASE 2025 ZIPs")
    for path in archives:
        if path.name not in ARCHIVES or file_md5(path) != ARCHIVES[path.name]:
            raise ValueError(f"Unknown archive name or Zenodo MD5 mismatch: {path}")
        print(f"Verified archive MD5: {path.name}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(archives):
        excluded = Counter()
        formats = Counter()
        with ZipFile(path) as archive:
            for info in archive.infolist():
                member = PurePosixPath(info.filename)
                if info.is_dir() or len(member.parts) < 3 or member.parent.name != "supplemental":
                    continue
                match = SUPPLEMENTAL.fullmatch(member.name)
                if match is None or match[1].lower() != "noise":
                    excluded["clean_machine" if match else "unrecognized"] += 1
                    continue
                machine = member.parts[-3]
                if not re.fullmatch(r"[A-Za-z0-9_-]+", machine):
                    raise ValueError(f"Unexpected machine directory: {member}")
                wav = archive.read(info)
                fmt = sf.info(io.BytesIO(wav))
                relative = Path(machine, member.name)
                target = output / relative
                target.parent.mkdir(exist_ok=True)
                if target.exists() and target.read_bytes() != wav:
                    raise ValueError(f"Conflicting noise file at {target}")
                if not target.exists():
                    target.write_bytes(wav)
                formats[(fmt.duration, fmt.samplerate, fmt.channels)] += 1
                rows.append(dict(
                    file=relative.as_posix(), source_machine=machine, source_zip=path.name,
                    md5=hashlib.md5(wav).hexdigest(), duration_s=fmt.duration,
                ))
        print(f"{path.name}: noise formats (seconds, Hz, channels) {dict(formats)}; "
              f"excluded supplemental entries {dict(excluded)}", flush=True)
    with (output / "noise_manifest_source.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Collected {len(rows)} noise files in {output}", flush=True)
    return rows


def segment_correlation(template: np.ndarray, audio: np.ndarray) -> float:
    """Return the largest absolute, zero-mean normalized correlation over lags."""
    template = template - template.mean()
    if template.size > audio.size or not np.any(template):
        return 0.0
    width = template.size
    centered_audio = audio - audio.mean()
    sums = np.concatenate(([0.0], np.cumsum(centered_audio)))
    squares = np.concatenate(([0.0], np.cumsum(centered_audio ** 2)))
    variance = squares[width:] - squares[:-width] - (sums[width:] - sums[:-width]) ** 2 / width
    scale = np.sqrt(np.maximum(variance, 0.0)) * np.linalg.norm(template)
    correlation = correlate(centered_audio, template, mode="valid", method="fft")
    valid = scale > np.finfo(np.float64).eps
    return min(1.0, float(np.max(np.abs(correlation[valid]) / scale[valid]))) if valid.any() else 0.0


def check_overlap(fan_root: Path, noise_root: Path, rows: list[dict], seed: int) -> None:
    """Check every file hash and run a reproducible waveform spot check."""
    fan_hashes = defaultdict(list)
    fan_pcm_hashes = defaultdict(list)
    fan_samples = defaultdict(list)
    rng = random.Random(seed)
    for clip in fan_index(fan_root):
        path = fan_root / clip.path
        fan_hashes[file_md5(path)].append(clip.clip_id)
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        for index, channel in enumerate(samples.T):
            digest = hashlib.md5(channel.astype("<f4", copy=False).tobytes()).hexdigest()
            fan_pcm_hashes[sample_rate, digest].append((clip.clip_id, index))
        fan_samples[(clip.partition, clip.domain, clip.label)].append(path)
    exact = [(row["file"], fan_hashes[row["md5"]]) for row in rows if row["md5"] in fan_hashes]
    pcm_exact = []
    for row in rows:
        samples, sample_rate = sf.read(noise_root / row["file"], dtype="float32", always_2d=True)
        for index, channel in enumerate(samples.T):
            digest = hashlib.md5(channel.astype("<f4", copy=False).tobytes()).hexdigest()
            if matches := fan_pcm_hashes.get((sample_rate, digest)):
                pcm_exact.append((row["file"], index, matches))
    fan_tagged = [row["file"] for row in rows if row["source_machine"].lower() == "fan"]
    print(f"Exact WAV-MD5 matches across all files: {exact}")
    print(f"Exact decoded channel matches across all files: {pcm_exact}")
    print(f"Same-machine-type flags: {len(fan_tagged)} files under fan/ in the noise manifest")

    by_machine = defaultdict(list)
    for row in rows:
        by_machine[row["source_machine"]].append(row["file"])
    noise_sample = [path for paths in by_machine.values()
                    for path in rng.sample(paths, min(3, len(paths)))]
    fan_sample = [(path.name, sf.read(path, dtype="float64", always_2d=True)[0])
                  for paths in fan_samples.values() for path in rng.sample(paths, min(3, len(paths)))]
    threshold = 0.95
    for name in noise_sample:
        samples = read_noise(noise_root / name, FAN_SAMPLE_RATE)
        width = min(FAN_SAMPLE_RATE, len(samples))
        offsets = {0, (len(samples) - width) // 2}
        peak, match, channel = max(
            (segment_correlation(samples[offset:offset + width], audio[:, channel]), name, channel)
            for offset in sorted(offsets) for name, audio in fan_sample for channel in (0, 1)
        )
        print(f"{name}: peak |correlation| {peak:.3f} vs {match} channel {channel}"
              + (" (possible overlap)" if peak >= threshold else ""))
    print(f"Correlation spot check: {len(noise_sample)} noise files, {len(fan_sample)} "
          f"Fan clips, both mics, threshold {threshold}. Shared recording provenance is unverified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=NOISE_ROOT)
    parser.add_argument("--fan-root", type=Path, default=FAN_ROOT)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    rows = collect_noise(args.archives, args.output)
    check_overlap(args.fan_root, args.output, rows, args.seed)


if __name__ == "__main__":
    main()
