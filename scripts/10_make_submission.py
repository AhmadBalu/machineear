"""Build the course ZIP from the ACL paper, A1 poster and participation proof."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "docs/team.json").read_text(encoding="utf-8"))


def video_link(value: str) -> str:
    parsed = urlsplit(value)
    hosts = {"youtu.be", "youtube.com", "www.youtube.com", "drive.google.com"}
    if parsed.scheme != "https" or parsed.netloc not in hosts or not parsed.path.strip("/"):
        raise argparse.ArgumentTypeError("Use the direct YouTube or Google Drive video URL")
    if not re.fullmatch(r"https://[A-Za-z0-9./?&=_\-%]+", value):
        raise argparse.ArgumentTypeError("Use a plain URL without spaces or tracking fragments")
    return value


def compile_paper(source: Path) -> Path:
    pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
    tectonic = shutil.which("tectonic")
    if pdflatex and bibtex:
        tex = [pdflatex, "-halt-on-error", "-interaction=nonstopmode", "main.tex"]
        for command in (tex, [bibtex, "main"], tex, tex):
            subprocess.run(command, cwd=source, check=True)
    elif tectonic:
        subprocess.run([tectonic, "-X", "compile", "--keep-logs", "main.tex"],
                       cwd=source, check=True)
    else:
        raise SystemExit("Install Tectonic or pdfLaTeX and BibTeX to rebuild the ACL report")
    log = (source / "main.log").read_text(encoding="utf-8", errors="replace")
    if "undefined references" in log or "undefined citations" in log:
        raise SystemExit("The compiled report has unresolved references or citations")
    return source / "main.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poster", type=Path, default=ROOT / "poster/poster.pdf")
    parser.add_argument("--participation", type=Path, nargs="+", default=[])
    parser.add_argument("--video-url", type=video_link)
    parser.add_argument("--draft", action="store_true", help="Build a clearly named review ZIP")
    args = parser.parse_args()
    if not args.draft and (not args.video_url or not args.participation):
        parser.error("Final packaging requires --video-url and --participation. Use --draft for review.")
    if not args.poster.is_file() or args.poster.suffix.lower() != ".pdf":
        parser.error("--poster must be an existing A1 poster PDF")
    for path in args.participation:
        if path.suffix.lower() not in {".pdf", ".png"} or not path.is_file():
            parser.error(f"Participation evidence must be an existing PDF or PNG: {path}")
    if len({path.name.lower() for path in args.participation}) != len(args.participation):
        parser.error("Participation filenames must be distinct")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    suffix = "_DRAFT" if args.draft else ""
    target = dist / f"CS4085_Project_Group{META['group']}_MachineEar{suffix}.zip"
    with TemporaryDirectory(dir=dist) as temporary:
        stage = Path(temporary)
        source = stage / "paper"
        shutil.copytree(ROOT / "paper", source, ignore=shutil.ignore_patterns("*.aux", "*.log", "*.bbl", "*.blg", "*.out"))
        for path in (ROOT / "results/tables").glob("*.tex"):
            shutil.copy2(path, source / "tables" / path.name)
        for path in (ROOT / "results/figures").glob("*.p[dn][fg]"):  # .pdf and .png
            shutil.copy2(path, source / "figures" / path.name)
        if args.video_url:
            url = args.video_url.replace("%", r"\%").replace("&", r"\&")
            (source / "submission_video.tex").write_text(
                r"\renewcommand{\MachineEarVideo}{Video: \texttt{\href{" + url + "}{" + url + "}}}\n",
                encoding="utf-8",
            )
        pdf = compile_paper(source)
        interim_zip = stage / target.name
        with ZipFile(interim_zip, "w", ZIP_DEFLATED) as archive:
            archive.write(pdf, "1_Report.pdf")
            archive.write(args.poster, "2_Poster.pdf")
            if not args.participation:
                archive.writestr("3_Participation/", "")
            for path in args.participation:
                archive.write(path, f"3_Participation/{path.name}")
        review_pdf = dist / ("1_Report_DRAFT.pdf" if args.draft else "1_Report.pdf")
        shutil.copy2(pdf, review_pdf)
        interim_zip.replace(target)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
