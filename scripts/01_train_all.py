"""Launch every training run as an isolated process, with limited concurrency.

Each run is ``python -m machineear.train``; finished runs are skipped so the
orchestrator can be re-invoked after an interruption.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from tempfile import TemporaryDirectory
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from machineear.repro import complete_run

RESULTS = ROOT / "results" / "raw" / "runs"
LOG_DIR = ROOT / "results" / "raw" / "logs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["M0", "M0c", "M1"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=None, help="Override per-job thread counts (M0c 3, others 5)")
    parser.add_argument("--extra", nargs="*", default=[],
                        help="model:kwarg=value runs, e.g. M1:channels=8")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, {}) for m in args.models for s in args.seeds]
    for item in args.extra:
        model, kw = item.split(":", 1)
        key, value = kw.split("=", 1)
        jobs.append((model, args.seeds[0], {key: int(value)}))

    RESULTS.mkdir(parents=True, exist_ok=True)

    def launch(job):
        model, seed, extra = job
        name = model
        if extra.get("channels", 16) != 16:
            name = f"{model}ch{extra['channels']}"
        folder = RESULTS / f"{name}_seed{seed}"
        threads = args.threads if args.threads is not None else (3 if model == "M0c" else 5)
        expected = dict(model=name, seed=seed, epochs_requested=args.epochs,
                        patience=args.patience, threads=threads)
        if complete_run(folder, **expected):
            return f"skip {name} seed {seed}"
        cmd = [sys.executable, "-m", "machineear.train", "--model", model,
               "--seed", str(seed), "--epochs", str(args.epochs),
               "--patience", str(args.patience)]
        for key, value in extra.items():
            cmd += [f"--{key}", str(value)]
        env = os.environ.copy()
        env.update({"MACHINEEAR_DATA_ROOT": os.environ.get("MACHINEEAR_DATA_ROOT", str(ROOT / "data")),
                    "MACHINEEAR_RESULTS": str(ROOT / "results"),
                    "TF_NUM_INTRAOP_THREADS": str(threads),
                    "TF_NUM_INTEROP_THREADS": "1",
                    "TF_CPP_MIN_LOG_LEVEL": "2",
                    "PYTHONPATH": str(ROOT / "src")})
        log = LOG_DIR / f"{name}_seed{seed}.log"
        # An interrupted job must never pair an old summary with new partial weights.
        with TemporaryDirectory(dir=RESULTS.parent) as tmp:
            with log.open("w", encoding="utf-8") as fh:
                result = subprocess.run(cmd + ["--out", tmp], cwd=ROOT, env=env,
                                        stdout=fh, stderr=subprocess.STDOUT)
            staged = Path(tmp) / folder.name
            if result.returncode or not complete_run(staged, **expected):
                raise RuntimeError(f"Training failed for {folder.name}. See {log}")
            folder.mkdir(exist_ok=True)
            (folder / "run.json").unlink(missing_ok=True)
            for path in staged.iterdir():
                if path.is_file() and path.name != "run.json":
                    path.replace(folder / path.name)
            (staged / "run.json").replace(folder / "run.json")
        return f"done {name} seed {seed} ({log.name})"

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for message in pool.map(launch, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
