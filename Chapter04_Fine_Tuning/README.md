# Chapter 4 · Fine-Tuning Foundation Models for Your Domain

Code for *Hands-On Open-Source Foundation Models for Time Series Forecasting* (Packt), Chapter 4.

Chapter 3 forecast four datasets with open foundation models zero-shot. This chapter trains them on our own
history and asks whether, when and how fine-tuning pays: which strategy (bias correction, context adaptation,
head only, last blocks, BitFit, LoRA, DoRA, full fine-tuning, L2-SP, LP-FT, WiSE-FT, replay, global fine-tuning,
covariate adapters, ensembles), which model, how much data, which settings, and at what cost in accuracy
elsewhere. Every fine-tuned model is scored on exactly Chapter 3's test windows, with Chapter 3's metric code,
against Chapter 3's zero-shot forecasts.

## How this chapter uses Chapter 3

This folder holds no data of its own. It reads Chapter 3's datasets (`input_timeseries/`), split manifest
(`data/splits/`) and stored zero-shot results (`results/`) from the folder `Chapter03_Zero_Shot_Forecasting`
next to it, as in the book's repository, and imports Chapter 3's code from `src/`. None of Chapter 3's notebooks
needs to run. The first code cell of every notebook calls `ch04_finetune.bridge.connect`, which finds Chapter 3's
folder (or the folder named by the environment variable `CH03_ROOT`) and checks a fingerprint of each dataset
file against `configs/finetune.yaml`.

## The protocol in one paragraph

Each model is fine-tuned once per dataset and strategy, on rows that all lie before the dataset's earliest test
window (the cut: 8 July 2025 for D1 and D2, 1 August 2023 for D3 and D4, 10 December 2024 for B1, 12 December 2024
for B2). Chapter 3's validation windows (five 30-step windows for daily data, three 12-month windows for monthly
data, ending at the cut) decide early stopping and every setting; if no training step beats the zero-shot model on
them, the zero-shot weights are kept. The same weights then forecast every test window of Chapter 3 with the same
contexts. The run a practitioner would deploy is the one with the lowest validation score, never the one with the
best test score. Notebook 00 explains and checks the protocol.

## Notebooks

**Notebook 01 is the one mandatory notebook of this chapter.** Run it, ideally with `FULL_RUN = True` (about
4 minutes on a Colab GPU, 12 minutes on a 4-core CPU): it fine-tunes Chronos-Bolt end to end under the chapter's
protocol. Every other notebook is optional. Its results are stored in `results/`, so you can read it as it is, or
run it in its default quick-check mode (`FULL_RUN = False`, between a few seconds and about 2 minutes on a laptop
CPU) to see the code work. All 30 notebooks in quick-check mode take about 47 minutes on a CPU, plus the first
download of each model. Recomputing every full run (`FULL_RUN = True` everywhere) took the authors about two and a
half hours on Colab GPUs, where the stored results were made, and takes about 21 to 23 hours on a 4-core CPU; the
run time of each notebook is in the table at its top.

| Notebook | What it does | Environment |
|---|---|---|
| [00 · Bridge and protocol](00_bridge_and_protocol.ipynb) | Chapter 3's data and the scores to beat; the protocol and its leakage checks; training windows; the strategy menu with live parameter counts; which open models can be fine-tuned | `env-ft-core` |
| [01 · A first fine-tune: Chronos-Bolt](01_first_fine_tune_chronos_bolt.ipynb) **(mandatory)** | full fine-tuning of Chronos-Bolt on D1 and D3: the loss, the zero-shot control, the training curve, test scores by horizon, bias, intervals, a Diebold-Mariano test, bias correction | `env-ft-core` |
| [02 · The strategy menu: Chronos-Bolt and Chronos-2](02_strategies_chronos_bolt_chronos2.ipynb) | eleven strategies for Chronos-Bolt on D1 and D3 with their maths, what each trains, cost against gain; Chronos-2 through its own `fit`, with and without covariates (D2, D4) | `env-ft-core` |
| [03 · LoRA for TimesFM-2.5](03_lora_timesfm25.ipynb) | Google's Transformers and `peft` route, LoRA and BitFit, a corrected quantile loss, context-length adaptation | `env-ft-core` |
| [04 · TTM: IBM's recipe and three alternatives](04_ttm_head_bitfit_full.ipynb) | head only (IBM's recipe), BitFit, full fine-tuning and LP-FT for both TTM branches | `env-ft-core` |
| [05 · MOMENT: the model Chapter 3 left out](05_moment_linear_probe.ipynb) | a linear probe (one head per horizon) and full fine-tuning of a model pretrained by masked reconstruction | `env-moment` |
| [06 · Moirai-1.1 with the uni2ts loss](06_moirai_finetune.ipynb) | full and head-only fine-tuning with `uni2ts`'s mixture likelihood, D3's metals as one group | `env-ft-moirai` |
| [07 · Toto-1.0](07_toto1_finetune.ipynb) | full fine-tuning with Datadog's next-patch objective (mixture likelihood plus robust loss) | `env-ft-toto1` |
| [08 · Lag-Llama: full fine-tuning and few-shot data](08_lag_llama_few_shot.ipynb) | the authors' estimator route; fine-tuning on the last one, two or five years, and what it does to interval coverage | `env-ft-lagllama` |
| [09 · How much data, and which settings?](09_data_budget_and_hyperparameters.ipynb) | data-budget curves for four models and strategies, learning rates and LoRA ranks, the cost of choosing on validation | `env-ft-core` |
| [10 · Forgetting and robust fine-tuning](10_forgetting_and_robust_fine_tuning.ipynb) | fine-tuned on one dataset, scored on all four; LoRA, L2-SP, replay and WiSE-FT as remedies; one global model | `env-ft-core` |
| [11 · Covariate adapters and ensembles](11_covariate_adapters_and_ensembles.ipynb) | ridge and LightGBM residual adapters on frozen models (D2, D4); mean, median and validation-weighted ensembles | `env-ft-core` |
| [11b · TTM with its exogenous mixer](11b_ttm_exogenous_mixer.ipynb) | TTM fine-tuned with the covariates of D2 and D4: decoder channel mixing and the forecast channel mixer, new layers started at zero, leakage checks, against TTM fine-tuned on the target alone (04) | `env-ft-core` |
| [11c · Moirai-1.1 fine-tuned with its covariates](11c_moirai_covariates.ipynb) | Moirai-1.1 fine-tuned with the known-future and past-only covariates of D2 and D4 on the `uni2ts` loss, against Notebook 06's runs on the target alone | `env-ft-moirai` |
| [12 · Evaluation: zero-shot against fine-tuned](12_evaluation_zero_shot_vs_fine_tuned.ipynb) | each model's deployed run against Chapter 3's models: rankings, gains, Diebold-Mariano, MCB, gains by horizon, cost | `env-ft-core` |
| [13 · When to fine-tune: a decision guide](13_decision_guide.ipynb) | the evidence in one table, the decision guide, the desks of Chapter 3 revisited, challenges and remedies | `env-ft-core` |
| [14 · Every fine-tuning method on one dataset: oil prices](14_fine_tuning_methods_on_oil.ipynb) | Chronos-Bolt retrained with each of its eight methods on the WTI oil prices (B1), each with its own weights and as the protocol deploys it, against all 35 zero-shot models of Chapter 3; the chapter's other methods on oil in one table (GPU recommended) | `env-ft-core` |

### Bonus notebooks (B1 WTI crude oil, B2 US Treasury yields)

[`bonus/`](bonus/) holds a twin of every notebook from 01 to 13 for the two bonus datasets of Chapter 3, with the
same protocol and evaluation against Chapter 3's bonus zero-shot results and the random walk:
B01 (first fine-tune), B02 (strategy menu, Chronos-2 with the five yields as one group), B03 (TimesFM-2.5), B04
(TTM), B05 (MOMENT), B06 (Moirai-1.1), B07 (Toto-1.0), B08 (Lag-Llama), B09 (data budget), B10 (forgetting:
LoRA on oil and BitFit on the yields, each scored on the other three datasets, with WiSE-FT), B11 (ensembles; the bonus series have no covariates), B12
(evaluation) and B13 (decision guide for the oil and rates desks). Each uses the environment of its main twin.

### Run order

If you run more than Notebook 01, this order respects what each notebook reads:

1. Notebook 00 (checks that Chapter 3's folder is found and its data unchanged).
2. Notebooks 01 to 08 and B01 to B08, in any order; each needs only its own environment.
3. Notebooks 09 and 10 (and B09, B10). They read the runs of 01 to 08; with `FULL_RUN = True` they train their own
   study runs (Notebook 09 leaves Lag-Llama's few-shot runs to Notebook 08, which has the right environment).
4. Notebook 11 (and B11): it writes the ensemble forecasts that Notebook 12 scores.
   Notebooks 11b and 11c (covariate fine-tuning on D2 and D4) can run at this point or later, 11b first: they
   compare their runs with those of 02, 04, 06 and 11 (11c also with 11b's), and no later notebook reads them.
5. Notebook 12 (and B12): it writes the tables that Notebook 13 reads.
6. Notebook 13 (and B13).
7. Notebook 14, at any point after the bonus notebooks B01 to B11, whose oil runs it reads. It trains its own
   runs without the zero-shot fallback, stores them apart (`results/runs_own/`, `results/forecasts_own/`), and no
   other notebook reads them.

The stored results of every step are in `results/`, so any notebook also runs on its own.

## Environments

The fine-tuning libraries pin different versions of `torch`, `numpy` and `transformers`, so the chapter uses five
environments, the same split as Chapter 3:

| Environment | Python | Notebooks | Create it (from this folder) |
|---|---|---|---|
| `env-ft-core` | 3.12 | 00 to 04, 09 to 14, 11b, B01 to B04, B09 to B13 | `uv venv .venv-ft-core -p 3.12 && uv pip install -p .venv-ft-core -r requirements/env-ft-core.txt` |
| `env-moment` | 3.11 | 05, B05 | `uv venv .venv-moment -p 3.11 && uv pip install -p .venv-moment -r requirements/env-moment.txt && uv pip install -p .venv-moment --no-deps momentfm==0.1.4` |
| `env-ft-moirai` | 3.12 | 06, 11c, B06 | `uv venv .venv-ft-moirai -p 3.12 && uv pip install -p .venv-ft-moirai -r requirements/env-ft-moirai.txt` |
| `env-ft-toto1` | 3.12 | 07, B07 | `uv venv .venv-ft-toto1 -p 3.12 && uv pip install -p .venv-ft-toto1 -r requirements/env-ft-toto1.txt && uv pip install -p .venv-ft-toto1 --no-deps toto-ts==0.2.0` |
| `env-ft-lagllama` | 3.12 | 08, B08 | `uv venv .venv-ft-lagllama -p 3.12 && uv pip install -p .venv-ft-lagllama -r requirements/env-ft-lagllama.txt && uv pip install -p .venv-ft-lagllama --no-deps "git+https://github.com/time-series-foundation-models/lag-llama.git@df7531a"` |

`env-ft-core` has the same pins as Chapter 3's `env-core`, without the zero-shot-only models, plus `peft` (LoRA,
DoRA) and LightGBM. On an Apple silicon Mac, the models that support PyTorch's `mps` device train on the GPU
(Chronos-Bolt, TimesFM-2.5, TTM, MOMENT); Chronos-2, Moirai-1.1, Toto-1.0 and Lag-Llama train on the CPU.

**Google Colab.** Open a notebook, choose *Runtime > Change runtime type*, set *Runtime version* to 2026.07
(Python 3.12, which the chapter was tested with and which Notebooks 05 to 08 and B05 to B08 need) and the hardware
accelerator to a T4 GPU (a CPU is enough for 00, 12, 13, B12 and B13, where nothing trains), then choose *Runtime >
Run all*. The first code cell gets Chapters 3 and 4 and installs the notebook's environment with uv, including the
packages installed without their dependencies. Every notebook gets a fresh Colab session, so each installs only
its own environment. If the cell says it is restarting the session, wait, then choose *Runtime > Run all* again.

To run your own copy from Google Drive, put `Chapter03_Zero_Shot_Forecasting` and `Chapter04_Fine_Tuning` in the
same Drive folder (Chapter 4 reads Chapter 3's data and stored results), open the notebooks from there and set
`DRIVE_COPY` in the setup cell to the Chapter 4 folder's path on Drive (for example
`/content/drive/MyDrive/my_book_copy/Chapter04_Fine_Tuning`). The cell then mounts Drive and copies both chapters
from there instead of GitHub; if the GitHub repository has no Chapter 4 folder, it searches My Drive for one even
without `DRIVE_COPY`. With `SAVE_TO_DRIVE = True`, the default, `results/` stays on Drive: every run is saved there
as soon as it finishes, so it outlives the Colab session and later notebooks read it.

Training runs in float32 on every device by default: float16 can overflow in the T5 layers that Chronos-Bolt and
MOMENT use. `precision: auto` under `trainer:` in `configs/finetune.yaml` turns on mixed precision on a CUDA GPU
(bfloat16 on A100-class GPUs, float16 with loss scaling on a T4) for speed. Chronos-2 trains through its own
`fit`, which uses bfloat16 on A100-class GPUs and float32 elsewhere (a T4 included).

### Checking a re-run against the stored results

`scripts/reference/` summarises the stored results: every run record (validation score, step kept), the mean
test MASE and WQL of every forecast file, and the run the protocol deploys for each dataset and model. After
re-running notebooks with `FULL_RUN = True`, run

```bash
python scripts/compare_results.py          # on Colab: %run scripts/compare_results.py in an env-ft-core notebook
```

It lists the re-run records with their stored and new validation scores, the forecasts whose test MASE or WQL
moved by more than 10% (`--tol` changes that), and any dataset where the protocol now deploys another run, and
writes the three tables to `results/tables/retrain_comparison_*.csv`. A re-run does not match the stored runs to
the last digit. Another GPU, or a CPU, adds numbers in another order, and early stopping can then keep a
neighbouring step; Moirai-1.1, Toto-1.0 and Lag-Llama draw sample paths, and a different device draws other random
numbers from the same seed. Runs whose validation scores were close can swap places, so a changed deployment
between two near-equal runs is expected; a large gap is worth a look.

**Where the stored results come from.** The chapter was built and first run on a 4-core CPU. The stored results,
and every number quoted in the notebooks, come from the authors' re-run on Google Colab in December 2026: every
notebook with `FULL_RUN = True` on Colab GPUs, not all of the same type, except Notebook B09, whose budget runs of
one, two and five years on oil and the yields are the CPU runs. `scripts/reference/` summarises these results (223
run records, 338 forecasts, 42 deployed runs). Against the CPU runs, 327 of the 336 forecasts that both made kept
their test MASE and WQL within 10%, the median change of the test MASE was 0.1%, and the protocol deployed another
run for 4 of the 42 dataset and model pairs, each time between runs whose validation scores lay within about 5% of
each other: Lag-Llama on D1 now keeps its zero-shot weights, Chronos-Bolt on D3 deploys LoRA instead of DoRA, TTM
on B2 its head-only run, and TTM with its exogenous mixer on D4 its new layers. The two new forecasts are
Chronos-2's full fine-tunes on oil and the yields, which the guard rejected.

## Headline results

From Notebooks 09 to 14 (Notebook 13 brings the evidence together). A change in MASE is against the model's own
zero-shot forecasts (zero-shot Chronos-Bolt for MOMENT, which has no zero-shot forecast); negative is better.

- **Daily temperature (D1): small gains.** Six of the eight models deploy a run that trained, four of them beat
  their zero-shot forecasts on the test windows, and the mean change in MASE is -0.6%. TTM with its head retrained
  (0.658) and Chronos-Bolt with BitFit (0.661; 22,656 trained weights, 15 seconds on a Colab GPU) rank first and
  second among the 43 models of Notebook 12, against 0.672 for zero-shot Chronos-Bolt, Chapter 3's best. MCB
  cannot separate either from zero-shot Chronos-Bolt.
- **Monthly metal prices (D3): fine-tuning hurts.** Seven models deploy a run that trained, chosen on validation
  gains of up to 35%, and every one of them is worse than zero-shot Chronos-Bolt and the random walk on the test
  windows. Over the eight deployed runs the MASE is 24.1% worse than zero-shot on average and the RMSE 43.5% worse.
  The clear gain, TimesFM-2.5 with a context length chosen on validation (MASE 2.830, 15% better than its
  zero-shot forecasts), changes no weights, and CatBoost (2.545) stays ahead of every deployed run.
- **The validation windows decide the outcome.** Choosing a data budget, a learning rate or a LoRA rank on
  validation cost under 1% of test MASE on D1 against the best choice in hindsight (3.4% for TTM's head-only data
  budget), and up to 175% on D3 wherever it missed the best candidate (Notebook 09).
- **Forgetting depends on where the model was trained (Notebook 10).** Chronos-Bolt fine-tuned on temperature
  lost at most 14.7% on the other datasets; fine-tuned on the metal prices it lost 36% to 48% on the Treasury
  yields. One global model fine-tuned on all four datasets beat zero-shot and the per-dataset fine-tunes on all
  four, and on D3 Chapter 3's best model too (MASE 2.472 against CatBoost's 2.545).
- **Oil and Treasury yields (B1, B2): the protocol mostly keeps the zero-shot weights.** Four of the eight models
  on oil and five on the yields deploy a run with no trained weights, and no deployed run beats Chapter 3's best
  model (PatchTST-FM-r2 on oil, CatBoost on the yields) or the random walk. Lag-Llama's full fine-tune on oil
  passed the validation windows with a 43% gain and was 51% worse on test. In Notebook 14, Chronos-Bolt with BitFit
  is 9.0% better than zero-shot on oil (MASE 10.23) but still trails the random walk (9.94), and the protocol would
  not deploy it: it did not beat zero-shot on the validation windows.

## Choices made during the build

The chapter was planned before any code was written. Four things changed during the build, for the reasons given:

- **Covariate fine-tuning inside two models, in notebooks of their own.** The plan fine-tuned TTM, Toto-1.0 and
  Moirai-1.1 with their covariates inside the model notebooks. Each needs its own data path, so TTM's exogenous
  mixer is in Notebook 11b and Moirai-1.1 with its covariates in Notebook 11c, both on D2 and D4; Toto-1.0's
  exogenous features are not fine-tuned. Covariates are also covered by Chronos-2's own `fit` with covariates
  (Notebook 02) and by residual covariate adapters that work for any frozen model (Notebook 11).
- **A small grid instead of an Optuna search** for learning rates and LoRA ranks (Notebook 09): on a CPU each run
  takes minutes, and a few well-spread values show the sensitivity as clearly.
- **Step caps for the large models on a CPU.** TimesFM-2.5, Chronos-2 and Toto-1.0 train for at most 200 steps with
  batches of 16 windows and contexts of 512 to 1,024 steps; the smaller models use the chapter's 400 steps of 32
  windows. Every cap is in the adapter's code and in the run record.
- **Forgetting is measured for Chronos-Bolt only** (Notebook 10), with the four remedies and the global model; the
  same code (`ch04_finetune.robust`) runs any model with a training loss in the chapter's loop.

MLflow tracking is optional (`tracking: mlflow` in the configuration); every run always writes its JSON record.

## Folder layout

```
Chapter04_Fine_Tuning/
├── README.md                          this file
├── 00_ ... 14_*.ipynb                 the chapter's notebooks (11b and 11c: covariate fine-tuning on D2 and D4)
├── bonus/                             B01 to B13: Notebooks 01 to 13 for the bonus datasets B1 and B2
├── configs/finetune.yaml              protocol, trainer and strategy settings; fingerprints of Chapter 3's data
├── chapter_listings/                  first_fine_tune.py, the code printed in the chapter; lora_one_projection.py,
│                                      which the chapter names; three extra examples; each prints its output
├── src/ch04_finetune/                 shared code of the notebooks
│   ├── bridge.py                      finds Chapter 3's folder and checks its data
│   ├── protocol.py, windows.py        the cut, the validation and test windows, the training windows
│   ├── strategies.py, trainer.py      what each strategy trains; the training loop with early stopping
│   ├── runner.py                      one run: train, keep the best step or the zero-shot weights, forecast,
│   │                                  write the record
│   ├── robust.py                      forgetting, L2-SP, replay, WiSE-FT and the global model (Notebook 10)
│   ├── residual.py                    residual covariate adapters (Notebook 11)
│   ├── study.py                       tables of the study notebooks (09 to 13); nothing here trains
│   ├── report.py, figures.py          figures and tables of the notebooks; figures of what each strategy trains
│   ├── compare.py, probabilistic.py   gains over Chapter 3's zero-shot runs, paired tests, interval checks
│   ├── architectures.py               MOMENT's architecture figure, in Chapter 3's drawing style
│   ├── tracking.py                    optional MLflow tracking beside each run's JSON record
│   └── adapters/                      one file per model; ttm_exog.py and moirai_cov.py are the covariate
│                                      versions of TTM and Moirai-1.1 (Notebooks 11b and 11c)
├── scripts/
│   ├── run_finetune.py                recompute stored runs: --model --strategies --datasets [--max-train-rows
│   │                                  --tag --lr --lora-rank --bias-correct]
│   ├── run_robust.py                  forgetting, WiSE-FT, replay and global runs
│   ├── run_adapt.py                   context adaptation and residual covariate adapters
│   ├── compare_results.py             compare a re-run with the stored results
│   ├── make_chapter_tables.py         Tables 4.2 and 4.3 of the chapter (results/tables/table_ch04_chapter_*)
│   ├── make_chapter_figures.py        Figures 4.1, 4.2, 4.4 and 4.5 of the chapter, as printed in the book
│   └── reference/                     the stored results in brief (runs, scores, deployed runs)
├── requirements/                      one pinned file per environment
├── results/
│   ├── forecasts/<dataset>/           <model>__<strategy>[_<tag>].csv: Chapter 3's long layout plus nine quantile
│   │                                  columns
│   ├── runs/<dataset>/                <label>.json: training curve, chosen step, validation scores, cost,
│   │                                  protocol, versions
│   ├── runs_robust/                   records of Notebook 10's runs that repeat a stored run
│   ├── forecasts_cross/               forecasts of other datasets by models fine-tuned elsewhere (Notebook 10)
│   ├── forecasts_wise/                WiSE-FT forecasts for every mixing weight (Notebook 10)
│   ├── forecasts_context/             forecasts for every context length (context adaptation)
│   ├── forecasts_own/, runs_own/      Notebook 14's runs without the zero-shot fallback (no notebook deploys
│   │                                  them)
│   ├── tables/                        every table; scores_per_forecast*.csv holds the metrics of each stored
│   │                                  forecast, rescored only when its file changes (each row keeps its MD5)
│   └── figures/                       every figure (PNG, and a vector PDF for the chapter's figures)
└── tests/                             protocol, leakage, windows, strategies, trainer, metrics, study tables,
                                       covariate fine-tuning (pytest)
```

Quick-check outputs (`results/*_smoke/`), fine-tuned weights (`checkpoints/`) and environments (`.venv*/`) are
not in git; the notebooks recreate them.

The notebooks read Chapter 3 and each other's results in this order:

```
Chapter 3's input_timeseries/, data/splits/ ─► every notebook (its setup cell checks them; 00 explains them)
Chapter 3's data ─► 01 to 08, B01 to B08, 11b, 11c ─► results/runs/, results/forecasts/
results/runs/, results/forecasts/ ─► 09, 10, B09, B10 ─► study runs, results/forecasts_cross/, forecasts_wise/
results/forecasts/ ─► 11, B11 ─► covariate-adapter and ensemble forecasts in results/forecasts/
results/forecasts/ + Chapter 3's results/ ─► 12, B12 ─► results/tables/table_ch04_12_*, table_ch04_B12_*
results/tables/ ─► 13, B13 ─► the evidence table and the decision guide
results/runs/B1/, results/forecasts/B1/ ─► 14 ─► results/runs_own/, results/forecasts_own/
results/tables/, results/figures/ ─► scripts/make_chapter_*.py ─► the chapter's Tables 4.2 and 4.3 and its plots
```

Recompute stored runs from the command line, for example:

```bash
python scripts/run_finetune.py --model chronos-bolt --strategies zero_shot lora full --datasets D1 D3
python scripts/run_robust.py --train D1 --strategy full --wise --score-on D3 B1 B2
python scripts/run_adapt.py --what residual --model chronos-bolt --datasets D2 D4
```

The chapter's tables and plots come from the stored results through two scripts, which train nothing (Chapter 3's
folder must sit beside this one):

```bash
python scripts/make_chapter_tables.py    # Tables 4.2 and 4.3 -> results/tables/table_ch04_chapter_*.csv
python scripts/make_chapter_figures.py   # Figures 4.1, 4.2, 4.4, 4.5 -> results/figures/fig_ch04_*.pdf and .png
```

`chapter_listings/first_fine_tune.py` is the code of the chapter's section *Your first fine-tune*, and
`chapter_listings/lora_one_projection.py` checks the chapter's LoRA equation on one projection; the other three
scripts there are short extra examples (Chronos-2's own LoRA fit, the leakage-safe cut and WiSE-FT).

Run the tests with `python -m pytest -q tests` (in `env-ft-core`).

## Data and model licences

The datasets are Chapter 3's; their sources and licences are listed in
[Chapter 3's README](../Chapter03_Zero_Shot_Forecasting/README.md#data-sources-and-licences).

The fine-tuned models start from these weights, which keep their own licences. A model you fine-tune from them is
bound by the licence of the weights it started from; Moirai-1.1's does not allow commercial use. No fine-tuned
weights are stored in this repository.

| Model | Checkpoint | Licence of the weights |
|---|---|---|
| Chronos-Bolt (small) | [`amazon/chronos-bolt-small`](https://huggingface.co/amazon/chronos-bolt-small) | Apache-2.0 |
| Chronos-2 | [`amazon/chronos-2`](https://huggingface.co/amazon/chronos-2) | Apache-2.0 |
| TimesFM-2.5 | [`google/timesfm-2.5-200m-transformers`](https://huggingface.co/google/timesfm-2.5-200m-transformers) | Apache-2.0 |
| TTM-r2 | [`ibm-granite/granite-timeseries-ttm-r2`](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) | Apache-2.0 |
| MOMENT-1 (small) | [`AutonLab/MOMENT-1-small`](https://huggingface.co/AutonLab/MOMENT-1-small) | MIT |
| Moirai-1.1 (small) | [`Salesforce/moirai-1.1-R-small`](https://huggingface.co/Salesforce/moirai-1.1-R-small) | CC-BY-NC-4.0 |
| Toto-1.0 | [`Datadog/Toto-Open-Base-1.0`](https://huggingface.co/Datadog/Toto-Open-Base-1.0) | Apache-2.0 |
| Lag-Llama | [`time-series-foundation-models/Lag-Llama`](https://huggingface.co/time-series-foundation-models/Lag-Llama) | Apache-2.0 |
