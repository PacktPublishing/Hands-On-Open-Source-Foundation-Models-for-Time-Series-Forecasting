# Validation, version 2: 21 December 2026

Version 2 adds Notebooks 00 and 02 to 07, extends Notebook 01 (MASE and WQL, the ETTh2 run, why Chronos's intervals
collapse) and adds ETTh2 and three Monash datasets. The checks below were run on a four-core laptop-class CPU with no
GPU, in the environment of `requirements/env-ch01.txt` on Python 3.12.

| Check | Outcome |
|---|---|
| All eight notebooks, run in order, each in a fresh Jupyter kernel (nbclient) | 8 of 8 ran without errors, in 817 seconds in total |
| A second run of Notebooks 02 to 07 | Forecasts of Notebooks 02, 03 and 04 byte-identical to the first run; the summaries of Notebooks 02, 06 and 07 differ only in measured run times |
| Rerun of the Zoo with `scripts/run_zoo.py` (ETTh1 and ETTh2) | Samples identical to the stored ones |
| Test suite (`python -m pytest -q`) | 104 passed |
| The 39 files of version 1 under `data/`, `results/` and `figures/` | Byte-identical to version 1 |
| Datasets | ETTh1, ETTh2 and the three Monash files are checked against their SHA-256 digests each time they are loaded |
| GIFT-Eval result files (commit `ba660bb`) | Checked against `results/gift_ba660bb/SHA256SUMS` each time they are loaded |
| Maths in the notebook text | Checked by a script for LaTeX commands that the Colab and GitHub renderers do not display |
| References | Every DOI checked against Crossref and every arXiv identifier against arXiv on 21 December 2026 |

## What the tests cover

The tests added in version 2 (`tests/test_new_notebooks.py`) check the new scores (sMAPE, the quantile rank used for
calibration, the Diebold-Mariano test), the Monash split and series counts (414, 767 and 366), which Monash datasets
Chronos saw in training, the GIFT-Eval panorama values, scoring of point-only forecasts, the nested subsets of
Notebook 07, the saved forecasts that Notebook 05 reads, and that every notebook has been run, has no error outputs and
no unfilled text. The tests of version 1 still cover the Zoo's scores, the seasonal naive rule, the saved results and
the teaching figures.

## Limits

Google Colab runs are not part of this record. Run times depend on the machine: Notebooks 06 and 07 print the times
they measure, and their text describes them in round numbers. The neural models in Notebooks 01, 04 and 07 use fixed
seeds, so a rerun on the same CPU gives the same forecasts; on another CPU type or on a GPU, small numerical
differences in training can change the last digits of their scores. Chronos-T5-Small and Chronos-Bolt-Small are pinned
to a model revision, recorded in `THIRD_PARTY_NOTICES.md`.
