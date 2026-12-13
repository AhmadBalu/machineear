"""Central path resolution for MachineEar.

Set ``MACHINEEAR_DATA_ROOT`` to a directory laid out like the DCASE baseline
(``dcase2026t2/dev_data/raw/fan``, ``machineear/``) to keep large data outside
the repository. Defaults to ``<repo>/data``.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MACHINEEAR_DATA_ROOT", REPO_ROOT / "data")).resolve()
FAN_ROOT = DATA_ROOT / "dcase2026t2/dev_data/raw/fan"
OUTPUT_ROOT = DATA_ROOT / "machineear"
NOISE_ROOT = DATA_ROOT / "noise_pool"
RESULTS_ROOT = Path(os.environ.get("MACHINEEAR_RESULTS", REPO_ROOT / "results")).resolve()
