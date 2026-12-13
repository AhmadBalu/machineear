"""Copy generated tables and figures into paper/ so LaTeX sees them."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_TABLES = ROOT / "results" / "tables"
SRC_FIGS = ROOT / "results" / "figures"
DST_TABLES = ROOT / "paper" / "tables"
DST_FIGS = ROOT / "paper" / "figures"


def main() -> None:
    DST_TABLES.mkdir(parents=True, exist_ok=True)
    DST_FIGS.mkdir(parents=True, exist_ok=True)
    tables = list(SRC_TABLES.glob("*.tex"))
    figures = [p for p in SRC_FIGS.iterdir() if p.suffix in (".pdf", ".png")]
    for path in tables:
        shutil.copy2(path, DST_TABLES / path.name)
    for path in figures:
        shutil.copy2(path, DST_FIGS / path.name)
    print(f"staged {len(tables)} tables and {len(figures)} figures")


if __name__ == "__main__":
    main()
