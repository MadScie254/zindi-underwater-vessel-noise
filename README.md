# Code bundle: Zindi Underwater Vessel Noise Challenge write-up (MadScie254)

Reproduces the analysis, tables, figures and submission files behind `writeup/MadScie254_writeup.pdf`.
Everything is seeded (42; v9 seeds 2027 and 3031). No credentials, no raw organiser data, and no VTUAD audio are included.

## What you must add (not redistributed)
* `data/acoustics/*.parquet`, `data/Test.csv`, `data/sample_submission.csv`, `data/stations.csv`, `data/recorders.csv`:
  the organisers' release (Zindi Data tab, `South_African_Real_Acoustics.zip` etc.). Unzip into `data/`.
* VTUAD v1.3.2 audio is **not needed**: the derived minute x 25-band energies the models use are included in
  `data/vtuad/tol_bands.npz` (13 declared clips) and `data/vtuad/tol_bands_ext.npz` (64 extra-class clips),
  with indices `tol_bands_index.csv`, `tol_bands_ext_index.csv` and `SHA256SUMS.txt`.
  v10 onward also uses all 509 strict-interval vessel clips: `data/vtuad_strict/strict_tol_bands.npz` (+ index and SHA-256 list).
  Source: Yuan et al., VTUAD v1.3.2, DOI 10.5281/zenodo.23037895, CC BY 4.0 (derived from Ocean Networks Canada).
  To rebuild them from the audio: `python src/convert_vtuad.py` (needs the three class zips in `data/vtuad/`) and
  `python src/fetch_vtuad_ext.py` (needs `pip install remotezip`; seeded, downloads ~64 clips by HTTP range reads).

## Environment
Python 3.13.5; `pip install -r requirements.txt` (numpy 2.5.5, pandas 3.0-3.1, pyarrow 26.0.1, scipy 1.18.1,
scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, CatBoost 1.2.10, matplotlib 3.11.2). CPU only; 8 cores, 15 GB RAM used.
The PDF is built from `writeup/main.tex` with `latexmk -pdf main.tex` (TeX Live, pdfLaTeX + BibTeX).

## Run order (run from the bundle root)
| Step | Command | Output | Time |
|---|---|---|---|
| 1 map / coverage figures | `python writeup/code/sa_relative_activity_maps.py` | `writeup/figures/fig02-08`, `sa_activity_summary.json` | ~10 s |
| 2 v3 / v4 (first models, `sub_v3_unmix.csv`, `sub_v4_ensemble.csv`) | `python src/train_v3_v4.py` | `reports/train_v3_v4.log`, `reports/v3_v4_metrics.json`, `submissions/` | ~1 min |
| 3 v5 / v6 recalibration (site x vessel OOF) | `python src/train_v5_v6.py` | `reports/v5_v6_*`, `submissions/sub_v5_blend.csv`, `sub_v6_recal.csv` | ~1 min |
| 4 v7 realistic-mixer negative result | `python src/train_v7.py --seed 2027 --tag v7` (and `--seed 3031 --tag v7s2`), `python src/v7_crosseval.py` | `reports/v7*_metrics.json`, `reports/v7_candidates/` | ~4 min / seed |
| 5 v9 (seeds 2027, 3031) | `python src/train_v9.py --seed 2027 --tag v9s2027` (and 3031) | `reports/v9s*_metrics.json`, `reports/v9_candidates/` | ~8 min / seed |
| 6 submission file v9 | mean of `reports/v9_candidates/sub_v9s2027_blend_BASE+V9F.csv` and `..s3031..`, clipped to [0,1] -> `submissions/sub_v9_blend.csv` | the uploaded file | seconds |
| 7 real-window response analysis | `python src/sa_real_eval.py` | `reports/real_eval/*` (per-window CSV, per-site summary, JSON) | ~2 min |
| 8 figures 1, 9, 10 | `python writeup/code/sa_real_eval_figures.py` (run after steps 1 and 7) | `writeup/figures/fig01, fig09, fig10` | ~5 s |
| 9 tables | `python writeup/code/make_tables.py` | `writeup/table_*.tex` | ~1 s |
| 10 PDF | `cd writeup && latexmk -pdf main.tex` | `writeup/main.pdf` | ~10 s |

Check each script's `--help`/argparse for the exact flags (`train_v7.py` and `train_v9.py` accept `--seed`, `--tag`, `--n`).
Small numeric differences across library versions or CPU thread counts are possible; the precomputed outputs used in the paper
are in `reports/` (metrics JSON and logs) and `submissions/`.

## Layout
* `src/` data conversion, mixers (`train_v3_v4.py`, `mixer_v7.py`), features (`unmix.py`, `features_v7.py`), models/validation
  (`train_v*.py`), real-window analysis (`sa_real_eval.py`), early diagnostics (`train_v1.py`, `train_v2.py`, `audit_v2_misses.py`,
  `forensic_eda.py`; the latter two include the early test-vs-SA duplicate diagnostic disclosed in the paper).
* `writeup/` LaTeX source, figures, table generators, VTUAD subset manifest.
* `reports/` metrics, logs, per-window real-data results, submission log. OOF arrays (`*.npz`) are omitted for size.
* `submissions/` the files uploaded to Zindi (v3, v4, v5, v6, v9, v10, v12, v13), earlier v1/v2, and prepared but not uploaded
  v10 cnn2seed, v11A and v11B.

## v10-v13 (added 11 Dec 2026)
* v10 simulator and LightGBM: `src/train_v10.py`; v10 CNN (uploaded `sub_v10_cnn9s7.csv`): `src/train_v10_cnn.py --holdout -1 --epochs 9 --per_epoch 40000 --seed 7 --tag v10cnn_full9s7` (needs `torch`, CPU build 2.15.0 was used; not in requirements.txt). Logs: `reports/train_v10*.log`.
* Pessimistic validation (OLD_T, OLD_A, V10, STRESS, BUSY, BUSY2) and busy-background training mixers (BTRAIN*): `src/pessim.py` generates mixtures; `src/pessim_models.py`, `src/pessim_models_b.py` fit per-fold models; `src/pessim_cnn.py` fits CNN folds; `src/pessim_full.py` fits on all sites and writes frozen Test predictions; `src/pessim_cat.py TRS TAG [leaves] [trees]` fits a LightGBM on a union of training mixers; `src/cat_seeds.py` adds CAT4 seeds; `src/pessim_select.py SEL COMP TAG` does nested selection; `src/pessim_table.py` builds tables. Batch scripts as run: `reports/pessim/run_v12.sh`, `run_v12b.sh`, `run_v13.sh`. Results: `reports/pessim/*.log`, `*.json`, `table_v11.json`; working notes: `reports/push099_notes.md`.
* Candidate files: `python src/make_v11.py` (v11A, v11B), `python src/make_v12.py` (v12), `python src/make_v13.py` (v13), from the bundle root. These read the included frozen Test predictions `reports/pessim/test_*.npz`, so the three uploaded/prepared files can be rebuilt without retraining. `python src/check_candidate.py submissions/<file>.csv` checks format.
* Regenerating the mixture and prediction arrays (`reports/pessim/*.npz`, about 1 GB, not included) takes several CPU-hours.
* Compliance: the v3-v9 mixer used edge-missingness 0.42/0.067 and p_zero 0.62 estimated from Test.csv input statistics (disclosed in the paper, doubtful under thread 35368). v10 onward uses a-priori 0.25/0.25 and 0.5.

## Compliance notes
No test window is matched to a released recording by any final-pipeline code. `Test.csv` is used for frozen inference and format checks only.
Parameters were tuned on out-of-fold synthetic mixtures, not on `Test.csv` or leaderboard scores (see the paper's disclosures).
Do not publish this bundle or the competition repository before the competition closes (13 Dec 2026).
