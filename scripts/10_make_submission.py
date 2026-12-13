"""Compile the paper, convert deck and poster, and build the submission ZIP."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "docs" / "team.json").read_text())
GROUP = f"Group{META['group']}"
ZIP_NAME = f"CS4085_Project_{GROUP}_MachineEar.zip"
DIST = ROOT / "dist"


def run(cmd, cwd=None, check=True):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd or ROOT, check=check, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def compile_paper() -> Path:
    paper = ROOT / "paper"
    run(["python", str(ROOT / "scripts" / "14_stage_paper_assets.py")])
    run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=paper, check=False)
    run(["bibtex", "main"], cwd=paper, check=False)
    for _ in range(2):
        run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=paper, check=False)
    log = (paper / "main.log").read_text(encoding="utf-8", errors="ignore")
    errors = [line for line in log.splitlines() if line.startswith("!")]
    pdf = paper / "main.pdf"
    if not pdf.is_file():
        raise SystemExit("paper/main.pdf missing")
    if errors:
        raise SystemExit("LaTeX errors:\n" + "\n".join(errors[:10]))
    shutil.copy(pdf, paper / "1_Report.pdf")
    return paper / "1_Report.pdf"


def convert_office(pptx: Path) -> Path:
    soffice = shutil.which("soffice") or r"C:\Program Files\LibreOffice\program\soffice.exe"
    run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pptx.parent), str(pptx)])
    pdf = pptx.with_suffix(".pdf")
    if not pdf.is_file():
        raise SystemExit(f"PDF conversion failed for {pptx}")
    return pdf


def copy_tree(src: Path, dst: Path):
    for path in src.rglob("*"):
        if ("__pycache__" in path.parts or path.name.endswith(".weights.h5")
                or path.name == "calibration.npy"):
            continue
        if path.is_file():
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def main() -> None:
    report = compile_paper()
    slides_pdf = convert_office(ROOT / "slides" / "slides.pptx")
    poster_pdf = convert_office(ROOT / "poster" / "poster.pptx")
    demo = ROOT / "demo" / "machineear_demo.mp4"
    if not demo.is_file():
        run(["python", str(ROOT / "scripts" / "09_make_demo.py")])

    staging = DIST / ZIP_NAME.replace(".zip", "")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    shutil.copy(report, staging / "1_Report.pdf")
    shutil.copy(slides_pdf, staging / "2_Slides.pdf")
    shutil.copy(poster_pdf, staging / "3_Poster.pdf")
    shutil.copy(ROOT / "README.md", staging / "README.md")
    shutil.copy(ROOT / "docs" / "AI_ASSISTANCE_LOG.md", staging / "AI_ASSISTANCE_LOG.md")
    (staging / "demo").mkdir(exist_ok=True)
    shutil.copy(demo, staging / "demo" / demo.name)

    code = staging / "code"
    for folder in ("src", "scripts", "configs", "splits", "tests", "docs", "results", "paper"):
        copy_tree(ROOT / folder, code / folder)
    for name in ("README.md", "requirements.txt", "LICENSE", ".gitignore", "CITATION.cff"):
        if (ROOT / name).is_file():
            shutil.copy(ROOT / name, code / name)
    (code / "poster").mkdir(exist_ok=True)
    shutil.copy(ROOT / "poster" / "poster.pptx", code / "poster" / "poster.pptx")
    (code / "slides").mkdir(exist_ok=True)
    shutil.copy(ROOT / "slides" / "slides.pptx", code / "slides" / "slides.pptx")

    zip_path = DIST / ZIP_NAME
    if zip_path.exists():
        zip_path.unlink()
    with zipfile_zip(zip_path) as zf:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(staging))
    size = zip_path.stat().st_size / 2**20
    print(f"Wrote {zip_path} ({size:.1f} MB)")
    for name in ("1_Report.pdf", "2_Slides.pdf", "3_Poster.pdf"):
        print(f"  {name}: {(staging/name).stat().st_size/2**20:.1f} MB")


def zipfile_zip(path: Path):
    import zipfile
    return zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    main()
