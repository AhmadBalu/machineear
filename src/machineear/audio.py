"""Read and inspect the original DCASE 2026 Fan WAVs."""

import argparse
from collections import Counter
from pathlib import Path
import wave

import numpy as np

from .settings import SETTINGS

from .paths import DATA_ROOT, FAN_ROOT, OUTPUT_ROOT, REPO_ROOT
FAN_SAMPLE_RATE = SETTINGS["audio"]["sample_rate"]
NEAR_CHANNEL = SETTINGS["audio"]["channel"]
FAN_FORMAT = (2, 2, FAN_SAMPLE_RATE, 160_000)


def load_near_channel(path: Path) -> tuple[np.ndarray, int]:
    """Return channel 0 as float32 PCM samples and the native sample rate."""
    with wave.open(str(path), "rb") as audio:
        if audio.getnchannels() != 2 or audio.getsampwidth() != 2:
            raise ValueError(f"Expected stereo, 16-bit Fan PCM in {path}")
        frames = audio.readframes(audio.getnframes())
        if len(frames) != audio.getnframes() * 4:
            raise ValueError(f"Truncated Fan WAV: {path}")
        samples = np.frombuffer(frames, dtype="<i2").reshape(-1, 2)
        return samples[:, NEAR_CHANNEL].astype(np.float32) / 32768, audio.getframerate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fan-root", type=Path, default=FAN_ROOT)
    args = parser.parse_args()
    paths = sorted(args.fan_root.glob("*/*.wav"))
    if not paths:
        parser.error(f"No Fan WAVs found under {args.fan_root}")
    formats = Counter()
    for path in paths:
        with wave.open(str(path), "rb") as audio:
            header = audio.getparams()[:4]
        formats[header] += 1
        if header != FAN_FORMAT:
            print(f"Different format: {path.name} {header}")
    for (channels, width, sample_rate, frames), count in sorted(formats.items()):
        print(f"{count} clips: {channels} channels, {8 * width}-bit PCM, "
              f"{sample_rate} Hz, {frames / sample_rate:g} s")


if __name__ == "__main__":
    main()
