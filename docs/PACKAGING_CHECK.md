# Packaging check (dry run) — MachineEar submission

Date: 2026-12-13 · Host: Windows 11 · Python 3.14.3
(`C:\Users\Damas\AppData\Local\Programs\Python\Python314\python.exe`)
Repo root: `C:\Users\Damas\Desktop\MachineEar\submission\machineear`

Scope: dry run of `scripts/10_make_submission.py`. Nothing was deleted; `dist/` was never
created because the pipeline aborts at its first command (see §1).

Tool inventory (all present):

| tool | resolved path / version |
|---|---|
| pdflatex | `C:\Users\Damas\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex` — MiKTeX-pdfTeX 4.23 (MiKTeX 25.12) |
| bibtex | same dir — MiKTeX-BibTeX 4.2 |
| pdftoppm / pdfinfo | same dir — poppler 24.04.0 |
| soffice | `C:\Program Files\LibreOffice\program\soffice.exe` (not on `PATH`; the script's hard-coded fallback is used) |

---

## 1. Paper compile — FAILS (exit 1 on every pass)

Commands exactly as the script issues them, `cwd = paper/`:

| # | command | exit |
|---|---|---|
| 1 | `pdflatex -interaction=nonstopmode main.tex` | **1** |
| 2 | `bibtex main` | 0 |
| 3 | `pdflatex -interaction=nonstopmode main.tex` | **1** |
| 4 | `pdflatex -interaction=nonstopmode main.tex` | **1** |

Because `run()` uses `subprocess.run(..., check=True)`, step 1 already raises and the whole
packaging script dies:

```
subprocess.CalledProcessError: Command '['pdflatex', '-interaction=nonstopmode', 'main.tex']'
returned non-zero exit status 1.
  File ".../scripts/10_make_submission.py", line 24, in compile_paper
  File ".../scripts/10_make_submission.py", line 19, in run
```
(script exit 1; `dist/` not created.)

### Errors in `paper/main.log` (7 × `!`, all real)

| line | error | cause |
|---|---|---|
| 1068 | `! Undefined control sequence.` `l.361 \ErrorText` | macro never defined |
| 1081 | `! Package pdftex.def Error: File 'figures/fig2_training.pdf' not found` | figure missing |
| 1097 | same, `figures/fig3_pauc_snr.pdf` | figure missing |
| 1113 | same, `figures/fig4_tradeoff.pdf` | figure missing |
| 1129 | same, `figures/fig5_scores.pdf` | figure missing |
| 1145 | same, `figures/fig6_speed.pdf` | figure missing |
| 1157 | `! Undefined control sequence.` `l.403 \ConclusionText` | macro never defined |

- `\ErrorText` / `\ConclusionText` are used in `main.tex` but not defined in the checked-in
  `paper/results_macros.tex` (35 `\newcommand`s, neither name present).
  `scripts/05_analyze.py:139-140` now emits `"ErrorText": ""` / `"ConclusionText": ""` — that
  edit (mtime 16:31) landed *after* `results_macros.tex` was written (16:17), so the file on disk
  still lacks them. A rerun of `05_analyze.py` fixes the compile error, but note the macros are
  emitted as **empty strings**: `\ErrorText{}` (the "Error analysis" paragraph) and
  `\ConclusionText` (the whole Conclusion section) would then render as *nothing* — the paper
  compiles but ships with an empty Conclusion. Real text is needed, not `""`.
- `paper/figures/` exists but is **empty**. `scripts/06_figures.py` writes to
  `results/figures/` only (`FIG = ROOT/"results"/"figures"`); no script copies figures into
  `paper/figures/`.

### References / citations

- Undefined references (4 warnings, last pass): `tab:main` (×2, lines 318/324),
  `tab:capacity` (line 329), `tab:quant` (line 329), plus `There were undefined references.`
  These surface in the PDF text as `Table ??` (3 occurrences: lines 103, 110, 111 of
  `pdftotext` output).
  Cause: `paper/tables/*.tex` are 180-byte placeholder stubs whose labels are
  `tab:table2main`, `tab:table3quant`, `tab:table4capacity` — the real generated tables
  (`results/tables/*.tex`, labels `tab:main`/`tab:quant`/`tab:capacity`) are never copied in.
- Undefined citations: **0** (bibtex exit 0, "You've used 10 entries"). `main.bbl` is current.

### Output

`paper/main.pdf` — **7 pages**, 188 118 bytes, page size 595.276 × 841.89 pt (A4).
No overfull `\hbox`. A4 is intentional here — `acl.sty:103` passes `a4paper` to `geometry`.

### Control experiment (proves the failure set is exactly these two causes)

Copied `paper/` to scratch, added five 1-page dummy PDFs in `figures/` and two
`\newcommand` stubs, then ran the same four commands:

```
PASS1_EXIT=0  BIBTEX_EXIT=0  PASS2_EXIT=0  PASS3_EXIT=0   ERRORS=0
7 pages, A4; 0 undefined citations; 6 undefined-reference warnings (tab:main/capacity/quant)
```

So once the 5 figures exist and the 2 macros are defined, the paper compiles cleanly; only the
placeholder-table references remain.

---

## 2. LibreOffice conversions — WORK (exit 0)

```
"C:\Program Files\LibreOffice\program\soffice.exe" --headless --convert-to pdf --outdir <dir> slides\slides.pptx   -> exit 0
"C:\Program Files\LibreOffice\program\soffice.exe" --headless --convert-to pdf --outdir <dir> poster\poster.pptx   -> exit 0
```
(converted into scratch to avoid clobbering the existing PDFs; output was byte-identical to the
committed ones: slides.pdf 412 494 B, poster.pdf 582 502 B — conversion is deterministic.)

| artefact | pages | page size | notes |
|---|---|---|---|
| `slides.pdf` | **14** | 959.981 × 540 pt (16:9) | no text overflow |
| `poster.pdf` | **1** | 1684.09 × 2383.91 pt (**A1**) | no text overflow |

Rendered with `pdftoppm -png` and inspected page by page (14 slides at 80 dpi; poster split into
6 crops at 110 dpi).

### Slides — no pane overflow, but 5 slides are missing their content

No clipped/overlapping text on any slide. Problems are content, not layout:

| slide | issue |
|---|---|
| 7 "Main results" | table area empty — `slides.pptx` contains **no table shapes at all** (`p:graphicFrame` absent in every slide part), so `table2_main.csv` was header-only when the deck was built (CSV regenerated 16:17, pptx 15:54). Text says "M2: size ratio nan, latency ratio nan". |
| 8 "Noise sweep" | image area blank — `fig3_pauc_snr.png` missing |
| 9 "Accuracy versus latency" | image area blank — `fig4_tradeoff.png` missing |
| 10 "Ablations" | both table slots empty — `table3_quant.csv` is header-only; `table4_capacity.csv` has 1 row (M0) |
| 12 "Where the model fails" | both image areas blank — `fig5_scores.png`, `fig6_speed.png` missing |

Literal placeholder values shipped in the deck: "M1 at 0 dB: **+0.0** pAUC points over M0
(95% CI **+0.0 to +0.0**)", "size **−0%**, latency **+0%**", "H1/H2 **not supported**".
`results/figures/` currently holds only `fig1_problem.png` and `fig_arch.png`.

### Poster — no pane overflow, but visible defects

- **`[Project logo]` placeholder still rendered** in the header (dashed box, top-right). The
  script never fills or removes that template shape.
- Fig. 1 panel is blank (image slot empty, caption "Fig. 1 · Healthy and faulty fan clips…"
  floats below ~2/3 page of white). Same for the `fig8_bars`/`fig9_poster_curves` slots and two
  empty dashed placeholder rectangles in the Results column. Cause:
  `insert_picture()` returns `None` silently when the file is missing
  (`07_make_poster.py:50-54`), so `fig7_demo.png`, `fig8_bars.png`, `fig9_poster_curves.png`
  never got inserted and nothing warned.
- Literal `nan` shipped: "M1 reaches **nan** pooled pAUC at 0 dB (+0.0 points over M0); M2 keeps
  **nan** at **0.00 MB**", "H1 Quality: +0.0 pts… Not supported", "Ablation: capacity control
  M0c = **nan** (+nan vs M1)", "**nan → nan**", "M2 is **0%** smaller and **+0%** in latency".
- Contradictory wording: "H1 · **Not supported** / Locality beats both the dense baseline and the
  matched control." and "H2 · Not supported / Size target met; latency target missed".
  (Hard-coded in `07_make_poster.py:136-139`, independent of the verdict.)
- "CORE TAKEAWAY | At 45k parameters…" is near-black text on a dark navy bar → effectively
  unreadable.
- Poster title reads "MachineEar: Tiny Convolutional Autoencoders for Noise-Robust Fan Anomaly
  Detection" — **drops "and INT8 Quantization"**, i.e. differs from `team.json` and the paper title
  (`07_make_poster.py:82-83`).

---

## 3. Files `scripts/10_make_submission.py` expects

Every path the script itself opens or copies **exists** — the strict "missing input" list is empty:

| expected | status |
|---|---|
| `paper/main.tex`, `results_macros.tex`, `references.bib`, `acl.sty`, `acl_natbib.bst` | OK |
| `slides/slides.pptx`, `poster/poster.pptx` | OK |
| `demo/machineear_demo.mp4` | OK (so `09_make_demo.py` is skipped) |
| `README.md`, `docs/AI_ASSISTANCE_LOG.md` | OK |
| folders `src scripts configs splits tests docs results paper` | all present |
| `README.md requirements.txt LICENSE .gitignore CITATION.cff` | all present |

What is missing are **upstream artefacts the script never validates**, and which break the build
before any of the above matters:

| missing | needed by |
|---|---|
| `paper/figures/fig2_training.pdf` | `main.tex:365` |
| `paper/figures/fig3_pauc_snr.pdf` | `main.tex:373` |
| `paper/figures/fig4_tradeoff.pdf` | `main.tex:381` |
| `paper/figures/fig5_scores.pdf` | `main.tex:389` |
| `paper/figures/fig6_speed.pdf` | `main.tex:397` |
| `results/figures/fig7_demo.png`, `fig8_bars.png`, `fig9_poster_curves.png` | poster image slots |
| `results/figures/fig3_pauc_snr.png`, `fig4_tradeoff.png`, `fig5_scores.png`, `fig6_speed.png` | slides 8, 9, 12 |
| `\ErrorText`, `\ConclusionText` macro definitions | `main.tex:361`, `main.tex:403` |
| real table content in `paper/tables/*.tex` (currently 180-byte stubs with wrong labels) | `main.tex:316,326,336` |

Also note: `paper/figures/` and `paper/tables/` have **no producer** — `05_analyze.py` writes
`results/tables/*.tex`, `06_figures.py` writes `results/figures/*`, and no copy step exists.
`07_make_poster.py:16` hard-codes the template at
`C:\Users\Damas\Desktop\MachineEar\Everything needed to be submitted\CS4085_Research_Poster_Template_A1 (1).pptx`,
outside the repo — the poster cannot be rebuilt from the submission.

---

## 4. `python -m py_compile scripts/*.py` — PASS

```
python -m py_compile scripts/*.py   -> exit 0   (18 files)
```
All 18 scripts compile individually (exit 0 each): `_inspect_procs.py`, `00_prepare_data.py`,
`00b_refit_scaler.py`, `01_train_all.py`, `01b_overfit_batch.py`, `02_evaluate.py`,
`03_export_quantize.py`, `04_benchmark.py`, `05_analyze.py`, `06_figures.py`,
`06b_extra_figures.py`, `07_make_poster.py`, `08_make_slides.py`, `09_make_demo.py`,
`10_make_submission.py`, `11_make_experiments_doc.py`, `12_after_training.py`,
`13_finalize_readme.py`.
**No syntax errors.** (`12_*`/`13_*` and the `05_analyze.py` edit appeared during this check,
16:31–16:34; all were re-compiled afterwards.)

Two notes on the new scripts:

- `12_after_training.py` runs `02→03→04→05→06→06b→11` only. It does **not** rebuild the poster,
  the slides, the demo or the ZIP, so `poster.pptx` / `slides.pptx` will stay stale unless
  `07_make_poster.py` / `08_make_slides.py` are run by hand afterwards.
- `12_after_training.py:50` does `os.environ["MACHINEEAR_DATA_ROOT"]` unguarded — `KeyError` if
  that variable is not exported in the shell that launches it.

Minor: `scripts/_inspect_procs.py` is a 261-byte ad-hoc psutil process probe (no `if __name__`
guard, prints to stdout). It is not part of the pipeline but *is* copied into `code/scripts/`
by `copy_tree`, so it would ship in the ZIP.

---

## What will break at submission time

1. **`10_make_submission.py` exits 1 immediately** at `pdflatex main.tex` → **no ZIP is produced**.
   Two independent causes: undefined `\ErrorText`/`\ConclusionText`, and 5 missing figure PDFs.
2. If the figures are supplied but the macros are not (or vice versa), it still fails at the same line.
3. `paper/main.pdf` would ship with `Table ??` in three sentences (placeholder table labels).
4. The deck and poster would ship with blank figure/table slots, literal `nan` values, `0%`/`+0.0`
   claims, a `[Project logo]` placeholder box and self-contradicting verdict text — all silent,
   because `insert_picture()`/`picture()`/`table_slide()` skip missing inputs without warning.
5. `convert_office()` only checks that the PDF *exists* afterwards. A failed conversion next to a
   stale `slides.pdf`/`poster.pdf` would pass unnoticed and ship the old deck.

### Minimal fix list (in pipeline order)

1. Define `\ErrorText` and `\ConclusionText` **with real text** — `05_analyze.py:139-140` currently
   emits `""`, which fixes the build but leaves the Error-analysis paragraph and the whole
   Conclusion empty. Optionally drop the `\input`-style call sites from `main.tex`.
2. Produce `paper/figures/fig{2..6}*.pdf` (copy from `results/figures/` after `06_figures.py`).
3. Copy `results/tables/*.tex` → `paper/tables/` (real tables, correct `tab:main`/`tab:quant`/
   `tab:capacity` labels) instead of the hand-written stubs.
4. Regenerate `results/figures/fig7_demo.png`, `fig8_bars.png`, `fig9_poster_curves.png`, then
   rebuild `poster.pptx` and `slides.pptx` (they are stale: built 15:49/15:54, tables/analysis
   changed at 16:17).
5. Make the missing-input handling loud: raise instead of `return None` in
   `07_make_poster.py:insert_picture`, `08_make_slides.py:picture/table_slide`, and
   `10_make_submission.py:convert_office` (delete the target PDF before converting, so the
   existence check is meaningful).
6. Fill or delete the poster's `[Project logo]` shape; align poster title with `team.json`.
