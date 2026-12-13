"""Write a deterministic grouped or provisional clip-level Fan split."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import random
import re

from .audio import FAN_ROOT, OUTPUT_ROOT
from .settings import SETTINGS

FILENAME = re.compile(
    r"section_00_(source|target)_(train|test)_(normal|anomaly)_\d+_spd_(\d+)\.wav"
)
SPLIT_SEED = SETTINGS["split"]["seed"]
VALIDATION_FRACTION = SETTINGS["split"]["source_validation_fraction"]


@dataclass(frozen=True)
class FanClip:
    clip_id: str
    path: str
    partition: str
    domain: str
    label: str
    speed: str


def fan_index(fan_root: Path) -> list[FanClip]:
    clips = []
    with (fan_root / "attributes_00.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = PurePosixPath(row["file_name"])
            match = FILENAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unexpected Fan filename: {path}")
            domain, partition, label, speed = match.groups()
            relative_path = f"{partition}/{path.name}"
            if (path.parent.name != partition or row["d1p"] != "spd"
                    or row["d1v"] != speed or not (fan_root / relative_path).is_file()):
                raise ValueError(f"Fan filename, attributes, or actual path disagree: {row}")
            if partition == "train" and label != "normal":
                raise ValueError(f"Found an anomalous clip in training: {path}")
            clips.append(FanClip(path.name, relative_path, partition, domain, label, speed))
    if not clips or len({clip.clip_id for clip in clips}) != len(clips):
        raise ValueError("Fan metadata must contain unique clips")
    disk_paths = {path.relative_to(fan_root).as_posix() for path in fan_root.glob("*/*.wav")}
    if disk_paths != {clip.path for clip in clips}:
        raise ValueError("Fan WAVs on disk differ from the attribute inventory")
    return sorted(clips, key=lambda clip: clip.clip_id)


def validation_groups(
    sizes: Counter, eligible: set[str], target: int, seed: int, allow_approximate: bool,
) -> set[str]:
    """Choose whole groups whose combined size is closest to the holdout target."""
    ordered = sorted(eligible)
    random.Random(seed).shuffle(ordered)
    subsets = {0: ()}
    for group in ordered:
        for count, selected in list(subsets.items()):
            subsets.setdefault(count + sizes[group], (*selected, group))
    interior = [count for count in subsets if 0 < count < sizes.total()]
    if not interior:
        raise ValueError("The supplied recording groups cannot form a nonempty holdout")
    count = min(interior, key=lambda count: (abs(count - target), count))
    if count != target and not allow_approximate:
        raise ValueError(
            f"Whole groups cannot hold out exactly {target} clips; closest is {count}. "
            "Pass --allow-approximate to accept that count."
        )
    return set(subsets[count])


def read_recording_groups(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    group_by_clip = {row["clip_id"]: row["recording_group"].strip() for row in rows}
    if len(group_by_clip) != len(rows) or not all(group_by_clip.values()):
        raise ValueError("Recording-group CSV needs one nonempty recording_group per clip_id")
    return group_by_clip


def recording_holdout(
    clips: list[FanClip], source: list[FanClip], group_by_clip: dict[str, str],
    target: int, seed: int, allow_approximate: bool,
) -> set[str]:
    source_ids = {clip.clip_id for clip in source}
    if not source_ids.issubset(group_by_clip):
        missing = len(source_ids - group_by_clip.keys())
        raise ValueError(f"Missing recording-group IDs for {missing} source training clips")
    if group_by_clip.keys() - {clip.clip_id for clip in clips}:
        raise ValueError("Recording-group CSV contains unknown clip IDs")
    sizes = Counter(group_by_clip[clip.clip_id] for clip in source)
    target_groups = {
        group_by_clip[clip.clip_id] for clip in clips
        if clip.partition == "train" and clip.domain == "target" and clip.clip_id in group_by_clip
    }
    selected = validation_groups(
        sizes, set(sizes) - target_groups, target, seed, allow_approximate,
    )
    return {clip_id for clip_id in source_ids if group_by_clip[clip_id] in selected}


def write_split(
    fan_root: Path, output: Path, group_by_clip: dict[str, str] | None, *,
    seed: int = SPLIT_SEED, allow_approximate: bool = False,
) -> Counter:
    clips = fan_index(fan_root)
    source = [clip for clip in clips if clip.partition == "train" and clip.domain == "source"]
    target = round(len(source) * VALIDATION_FRACTION)
    if group_by_clip is None:
        validation = set(random.Random(seed).sample([clip.clip_id for clip in source], target))
        group_basis = SETTINGS["split"]["mode"]
        group_by_clip = {}
    else:
        validation = recording_holdout(clips, source, group_by_clip, target, seed, allow_approximate)
        group_basis = "recording_id"
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "clip_id", "path", "split", "domain", "label", "speed", "recording_group",
            "group_basis", "seed",
        ])
        for clip in clips:
            group = group_by_clip.get(clip.clip_id, "")
            split = "validation" if clip.clip_id in validation else clip.partition
            writer.writerow([
                clip.clip_id, clip.path, split, clip.domain, clip.label, clip.speed, group,
                group_basis, seed,
            ])
            counts[(split, clip.domain, clip.label)] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fan-root", type=Path, default=FAN_ROOT)
    parser.add_argument("--output", type=Path)
    split_mode = parser.add_mutually_exclusive_group(required=True)
    split_mode.add_argument("--recording-groups", type=Path,
                            help="CSV with clip_id and recording_group columns")
    split_mode.add_argument("--provisional-clip-split", action="store_true",
                            help="Hold out source clips individually when recording IDs are unavailable")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--allow-approximate", action="store_true")
    args = parser.parse_args()
    output = args.output or OUTPUT_ROOT / (
        SETTINGS["split"]["manifest"] if args.provisional_clip_split else "split.csv"
    )
    groups = None if args.provisional_clip_split else read_recording_groups(args.recording_groups)
    counts = write_split(
        args.fan_root, output, groups,
        seed=args.seed, allow_approximate=args.allow_approximate,
    )
    for (split, domain, label), count in sorted(counts.items()):
        print(f"{split} {domain} {label}: {count}")
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()
