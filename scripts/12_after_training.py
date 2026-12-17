"""Wait for every training run, then execute the post-training pipeline.

Started in the background while the last runs finish, so evaluation, export,
benchmarking, analysis and figures begin the moment the last run.json lands.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from machineear.repro import complete_run

RUNS = ROOT / "results" / "raw" / "runs"
LOG = ROOT / "results" / "raw" / "pipeline.log"
PY = sys.executable
EXPECTED = [f"{m}_seed{s}" for m in ("M0", "M0c", "M1") for s in (11, 22, 33)]
STEPS = ["02_evaluate.py", "03_export_quantize.py", "04_benchmark.py",
         "05_analyze.py", "06_figures.py", "06b_extra_figures.py",
         "11_make_experiments_doc.py"]


def done() -> list[str]:
    return [name for name in EXPECTED if complete_run(RUNS / name)]


def log(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"[{stamp}] {message}\n")
    print(f"[{stamp}] {message}", flush=True)


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log(f"waiting for {len(EXPECTED)} runs")
    deadline = time.time() + 3 * 3600
    while time.time() < deadline:
        finished = done()
        if len(finished) == len(EXPECTED):
            break
        log(f"{len(finished)}/{len(EXPECTED)} runs complete")
        time.sleep(120)
    finished = done()
    if len(finished) != len(EXPECTED):
        raise SystemExit("Missing completed runs: " + str(sorted(set(EXPECTED) - set(finished))))
    log(f"training complete: {len(finished)}/{len(EXPECTED)} -> {finished}")
    env = os.environ.copy()
    env.update({"MACHINEEAR_DATA_ROOT": os.environ.get("MACHINEEAR_DATA_ROOT", str(ROOT / "data")),
                "TF_NUM_INTRAOP_THREADS": "4", "TF_NUM_INTEROP_THREADS": "1",
                "PYTHONPATH": str(ROOT / "src"), "TF_CPP_MIN_LOG_LEVEL": "2"})
    status = {}
    for step in STEPS:
        start = time.time()
        log(f"start {step}")
        result = subprocess.run([PY, str(ROOT / "scripts" / step)], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        status[step] = {"returncode": result.returncode,
                        "seconds": round(time.time() - start, 1),
                        "tail": result.stdout[-800:]}
        log(f"{step} exit {result.returncode} in {status[step]['seconds']}s")
        if result.returncode:
            log(result.stdout[-1500:])
            break
    (ROOT / "results" / "raw" / "pipeline_status.json").write_text(json.dumps(status, indent=2))
    if result.returncode:
        raise SystemExit(f"{step} failed. See {LOG}")
    log("pipeline finished")


if __name__ == "__main__":
    main()
