# Research write-up (foundation)

Due 13 Dec 2026, 14:30 Africa/Nairobi. Target 4–6 pages (max 10 excluding references and this brief appendix), A4, one column, ~3 cm margins, 10–11 pt serif.

## Build the PDF

On a machine with TeX Live:

```bash
cd /workspace/zindi_vessel_noise/writeup
latexmk -pdf -halt-on-error main.tex
```

`pdflatex` is not installed on the analysis box used to draft this document, so the source is left ready to compile. Insert the Zindi username on the title page before submission.

## Regenerate figures

```bash
/workspace/zindi_vessel_noise/venv/bin/python \
  /workspace/zindi_vessel_noise/writeup/code/sa_relative_activity_maps.py
```

Outputs land in `writeup/figures/`. All levels are relative export-dB activity, not calibrated pressure.

## Re-run the share models (optional; not required to compile the paper)

VTUAD v1.3.2 subset must already be under `data/vtuad/` (see `VTUAD_SUBSET_MANIFEST.md`).

```bash
/workspace/zindi_vessel_noise/venv/bin/python /workspace/zindi_vessel_noise/src/convert_vtuad.py
/workspace/zindi_vessel_noise/venv/bin/python /workspace/zindi_vessel_noise/src/train_v3_v4.py
```

`Test.csv` is used only for inference after the procedure is frozen. Do not match test windows to released recordings.

## Upload checklist (when the write-up is finished)

- PDF + runnable code/notebook as two separate uploads, each ≤ 10 MB
- Remove any leftover template prompts
- Keep figures and tables inside the page limit; references and a brief appendix are excluded

## Update 8 Dec 2026
- TeX Live installed on the box; `latexmk -pdf main.tex` works. Final PDF: `MadScie254_writeup.pdf`. Code bundle: `code_bundle.zip` (README inside).
- New: `../src/sa_real_eval.py` (real-window response analysis), `code/sa_real_eval_figures.py`, `code/make_tables.py`. Run order is in the bundle README.
- Backup of the previous draft: `main.tex.bak_20261208_pre_final`.
- Do not push to GitHub while the repo is public (competition repo must stay private until 13 Dec).
