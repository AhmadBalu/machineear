"""Prepare noise pool, mixture manifest and patch caches.

Usage (from the repository root)::

    python scripts/00_prepare_data.py --noise-zip /path/to/dev_fan.zip
    python scripts/00_prepare_data.py            # reuse existing noise pool

The noise archive is verified against the MD5 published for the DCASE 2025
Fan development set before anything is extracted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import soundfile as sf

from machineear.audio import FAN_ROOT, OUTPUT_ROOT
from machineear.data import build_cache
from machineear.mixing import build_manifest
from machineear.noise_pool import ARCHIVES, file_md5
from machineear.paths import NOISE_ROOT, REPO_ROOT
from machineear.features import FEATURE_CONFIG, fit_scaler
from machineear.repro import prepare_inputs
from machineear.settings import SETTINGS


def extract_noise(archive: Path) -> int:
    """Extract ``*/supplemental/*noise*.wav`` from a verified DCASE 2025 zip."""
    digest = file_md5(archive)
    matches = [name for name, md5 in ARCHIVES.items() if md5 == digest]
    if not matches:
        raise SystemExit(f"Archive MD5 does not match any published DCASE 2025 set: {archive}")
    official = matches[0]
    rows = []
    NOISE_ROOT.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or len(parts) != 3 or parts[1] != "supplemental":
                continue
            name = Path(info.filename).name
            if not (name.startswith("section_00_noise") and name.endswith(".wav")):
                continue
            machine = parts[0]
            target = NOISE_ROOT / machine / name
            target.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(info)
            if target.exists() and target.read_bytes() != data:
                raise SystemExit(f"Conflicting noise file: {target}")
            target.write_bytes(data)
            fmt = sf.info(io.BytesIO(data))
            rows.append({"file": f"{machine}/{name}", "source_machine": machine,
                         "source_zip": official,
                         "md5": hashlib.md5(data).hexdigest(),
                         "duration_s": fmt.duration})
    if not rows:
        raise SystemExit("Archive contains no supplemental noise clips")
    with (NOISE_ROOT / "noise_manifest_source.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Extracted {len(rows)} noise clips to {NOISE_ROOT}", flush=True)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-zip", type=Path, action="append", default=[])
    parser.add_argument("--force-cache", action="store_true")
    args = parser.parse_args()
    if not FAN_ROOT.is_dir():
        raise SystemExit(f"Fan data not found at {FAN_ROOT}; set MACHINEEAR_DATA_ROOT")
    if args.noise_zip:
        for archive in args.noise_zip:
            extract_noise(archive)
    if not (NOISE_ROOT / "noise_manifest_source.csv").is_file():
        raise SystemExit(f"No verified noise pool in {NOISE_ROOT}; pass --noise-zip")
    prepare_inputs(REPO_ROOT / "splits", OUTPUT_ROOT, FAN_ROOT, FEATURE_CONFIG, fit_scaler)
    manifest = OUTPUT_ROOT / "mixture_manifest.csv"
    if not manifest.is_file():
        count = build_manifest(FAN_ROOT, NOISE_ROOT, manifest, SETTINGS["noise"]["seed"])
        print(f"Wrote {count} mixture rows to {manifest}", flush=True)
    report = build_cache(force=args.force_cache)
    print(report)


if __name__ == "__main__":
    main()
