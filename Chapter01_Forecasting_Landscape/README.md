# Chapter 1 · The New Forecasting Landscape: From ARIMA to Foundation Models

Code for *Hands-On Open-Source Foundation Models for Time Series Forecasting* (Packt), Chapter 1.

The chapter follows forecasting from models fitted to one series at a time (ARIMA, exponential smoothing) through
machine learning on lag features and deep networks to foundation models that forecast a new series without any
training. It sets up the vocabulary the rest of the book uses: horizons and information sets, point and probabilistic
forecasts, calibration, and benchmarks. Its lab, the Forecasting Zoo, runs AutoARIMA, N-HiTS and Chronos-T5-Small on
the same three 96-hour windows of transformer oil temperature in ETTh1.

This folder holds the eight notebooks behind the chapter:

- **Notebook 00** reads the five datasets of the chapter and the questions to ask of any series before choosing a
  model.
- **Notebook 01** is the chapter's lab, the Forecasting Zoo (Table 1.3), with the same protocol repeated on ETTh2.
- **Notebooks 02 to 04** run the three families of models on the Zoo's windows: statistical models, gradient boosting
  on lag features, and neural forecasters.
- **Notebook 05** scores the 20 forecasters of Notebooks 01 to 04 side by side and asks what each point and
  probabilistic score rewards.
- **Notebook 06** re-aggregates the published GIFT-Eval results of 24 models and runs a small benchmark of its own on
  three Monash datasets.
- **Notebook 07** measures what local, global and zero-shot models cost as the number of series grows from 10 to 767.

Start with Notebook 00 and then Notebook 01. No notebook needs a GPU. What each notebook does and what it shows, with
its key numbers, is set out under [What each notebook does and what it shows](#what-each-notebook-does-and-what-it-shows).

## Notebooks

| Notebook | What it covers | Data | Environment | Time on a laptop CPU |
|---|---|---|---|---|
| [00 · Reading the data](00_Reading_the_Data.ipynb) | Targets, frequency and horizon; past and known future covariates; decomposition; autocorrelation; stationarity tests read together | ETTh1, ETTh2, M4 hourly, Hospital, Tourism monthly | none on Colab; locally env-ch01 | under a minute |
| [01 · The Forecasting Zoo](01_Forecasting_Zoo.ipynb) | AutoARIMA, N-HiTS and Chronos-T5-Small on three 96-hour windows; MAE, sMAPE, MASE, CRPS and WQL; why Chronos's intervals collapse after 64 steps; the ETTh2 repeat | ETTh1, ETTh2 | none on Colab; locally env-ch01 | seconds (the optional rerun of the three models: about 2 minutes per transformer) |
| [02 · Statistical models](02_Statistical_Models.ipynb) | Naive rules, ETS and Holt-Winters, Theta, MSTL, TBATS and AutoARIMA: the maths, fitted parameters, residual checks and intervals | ETTh1, ETTh2 | env-ch01 | about 1.5 minutes |
| [03 · Gradient boosting on lag features](03_Gradient_Boosting_Lag_Features.ipynb) | Lag, rolling and calendar features; leakage checks; recursive and direct forecasts; global and local models; conformal intervals | ETTh1, ETTh2 | env-ch01 | about 2.5 minutes |
| [04 · Neural forecasters](04_Neural_Forecasters.ipynb) | N-BEATS (interpretable), N-HiTS, TFT and DeepAR with quantile and distribution losses; the N-BEATS decomposition; TFT's variable weights | ETTh1, ETTh2 | env-ch01 | about 2 minutes |
| [05 · Point and probabilistic forecasts](05_Point_and_Probabilistic_Forecasts.ipynb) | Which forecast each score rewards; proper scores, CRPS and WQL; calibration and sharpness; Diebold-Mariano tests; the quantile a decision needs | saved forecasts of Notebooks 01 to 04 | none on Colab; locally env-ch01 | seconds |
| [06 · Benchmarks: GIFT-Eval and Monash](06_Benchmarks_GIFT_Eval_and_Monash.ipynb) | The GIFT-Eval panorama of 24 models at a pinned commit; what an average hides; four statistical models and zero-shot Chronos-Bolt-Small on 1,547 Monash series | GIFT-Eval result files; M4 hourly, Hospital, Tourism monthly | env-ch01 | about 5 minutes |
| [07 · Scaling to thousands of series](07_Scaling_to_Thousands_of_Series.ipynb) | Time against the number of series for local, global and zero-shot models; cross-learning; an extrapolation to 100,000 series | Hospital | env-ch01 | about 2 minutes |

All eight together take about 14 minutes on a four-core laptop CPU, run one after another. The times assume
that the packages are installed and the Chronos-Bolt-Small weights are cached; on Colab the first cell also installs
the environment (a few minutes) and Notebooks 06 and 07 download the weights once (about 190 MB).
Colab's free CPU runtime has fewer cores than most laptops, so Notebooks 06 and 07, which fit the statistical models
in parallel, take longer there.

Every notebook uses the same split of ETTh1 and ETTh2 as the Zoo: forecast origins at hours 11520, 11616 and 11712
(24 October, 28 October and 1 November 2017), a 96-hour horizon, and only the hours before each origin as input. The
Monash datasets hold out the last horizon of every series (48 hours for M4 hourly, 12 months for Hospital, 24 months for
Tourism monthly).

## What each notebook does and what it shows

The notebooks build on each other in one direction. Notebook 00 reads the data. Notebook 01 is the chapter's lab, and
Notebooks 02 to 04 run the three families of models on the same three ETTh1 and ETTh2 windows. Notebook 05 scores
every forecast those four notebooks made, 20 forecasters in all. Notebooks 06 and 07 then leave the two transformers for
1,547 Monash series, first to compare models across many series and then to measure what each approach costs as the
number of series grows. Every number below is printed by the notebook named; timings come from a four-core laptop CPU
and will differ on other machines.

### Notebook 00 · Reading the data

**What it does.** It introduces the five datasets and measures the properties that decide which models can work on
them, before any model is fitted. Its sections cover the five datasets; two years of ETTh1's oil temperature; seasonal
cycles, seen in the autocorrelation function and measured with an MSTL decomposition; whether the level wanders, with
the ADF and KPSS tests read together, in levels and after differencing; what is known when (the target's history, past
covariates and known-future covariates); and how much the 1,547 Monash series differ from each other.

**What it shows.**

- ETTh1's oil temperature drifts more than it cycles. The trend has a strength above 0.9, while the daily and weekly
  cycles reach only about 0.23 and 0.26. This is why even the best forecasts of the Zoo miss by about 2 °C over 96
  hours. ETTh2's daily cycle is much stronger (about 0.57) and twice as wide.
- Some hours are not measurements. The 31st of every month holds one value for all 24 hours in every column of both
  files, 14 days in all. One of these filled days ends the history before the third Zoo window.
- In levels, ADF rejects a unit root and KPSS rejects stationarity for both transformers, the signature of a slow
  drift. After differencing the two tests agree.
- The six load columns are past covariates, usable only through their lags; the hour and the day of the week are
  known in advance. Treating a past covariate as known is leakage.
- The 1,547 Monash series span five orders of magnitude in level, with as little as six years of monthly history, so
  only scale-free scores such as MASE and WQL can compare them.

**In the chapter:** the section on reading the data, including Figure 1.1 (the MSTL decomposition).

### Notebook 01 · The Forecasting Zoo

**What it does.** It puts one model of each family on the same hours: AutoARIMA, refitted at every origin; N-HiTS
with a Normal output, trained once on ETTh1's training rows; and Chronos-T5-Small, zero-shot from the last 512 hours.
The seasonal naive rule is the reference. Each forecasts 96 hours ahead from three origins and returns 128 sample
paths. The notebook reads the saved samples, recomputes every score from them, adds MASE, RMSSE and WQL, explains how
each model produces its forecast distribution, and repeats the whole protocol on ETTh2. Section 7 reruns the three
models if you want to (about 2 minutes per transformer on a CPU).

**What it shows.**

- On ETTh1, AutoARIMA has the lowest MAE, CRPS and MASE (1.837 °C, 1.330 °C and 0.766). N-HiTS is close on CRPS
  (1.364 °C) despite a higher MAE, and Chronos-T5-Small beats the seasonal naive rule on MAE only narrowly (2.209
  against 2.287 °C).
- On ETTh2 the order reverses: N-HiTS has a MASE of 1.212, Chronos-T5-Small 1.289, AutoARIMA 1.542 and seasonal naive
  1.607. The order follows how far the level of each test week moves from the last day before the origin, not a
  general superiority of one family.
- Accuracy and calibration are separate questions. The 80% intervals cover 95% of ETTh1's hours for AutoARIMA, 81%
  for N-HiTS and 34% (33.7%) for Chronos-T5-Small.
- Chronos-T5-Small's intervals collapse for two reasons the notebook traces. Its native horizon is 64 steps; steps 65
  to 96 are sampled after the median path is appended to the context and cover almost nothing. And the third window
  starts after a filled day, a flat context. Within 64 steps of an ordinary context its 80% interval covers 70% to 77%
  of the hours.
- Three windows illustrate but do not rank: the seasonal naive rule wins one ETTh1 window, and AutoARIMA both wins
  and loses ETTh2 windows by a wide margin.

**In the chapter:** the Forecasting Zoo section, Table 1.3 and Figure 1.6. Chapter 2 reuses this setup (the 512-hour
context, the 96-hour horizon, the three origins and the 33.7% coverage).

### Notebook 02 · Statistical models

**What it does.** It fits eight statistical models to both transformers at the three Zoo origins, each on the last 12
weeks (2,016 hours): naive, seasonal naive, AutoETS, a damped Holt-Winters model, the Theta method, MSTL with
exponential smoothing, TBATS and AutoARIMA, 48 fits in all. It gives the maths of each model, shows the fitted
parameters, turns symmetric intervals into the nine quantiles of the WQL, and checks the residuals with the Ljung-Box
test.

**What it shows.**

- No statistical model wins on both transformers. TBATS is best on ETTh1 (MASE 0.85, WQL 0.152) and AutoARIMA on
  ETTh2 (1.39 and 0.142).
- The criterion that chooses a model looks one step ahead. On ETTh1, AutoETS picks simple smoothing with a weight of
  0.9999, the naive rule in disguise, with the same point forecasts. The damped Holt-Winters model it rejects forecasts
  the first window far better (MASE 0.44 against 0.76), but is among the worst in the second (1.14).
- A good point forecast and an honest interval are separate achievements: Holt-Winters adapts slowly and its 80%
  interval covers only 58% of the hours.
- How much history a local model sees is a modelling choice. AutoARIMA on 12 weeks is worse than on the full history
  for ETTh1 (MASE 0.91 against 0.77) and better for ETTh2 (1.39 against 1.54).
- TBATS leaves the least residual structure and is the only model to pass the weekly Ljung-Box test. MSTL with
  exponential smoothing also handles both cycles, but is undone by the undamped trend it extrapolates in two of the
  three ETTh1 windows.
- One series at a time these models are fast: under 4 seconds per fit for every model except TBATS (5 to 10 seconds).

**In the chapter:** the statistical models subsection.

### Notebook 03 · Gradient boosting on lag features

**What it does.** It turns the series into a table with mlforecast (recent values, rolling means over the last day
and week, the hour of the day and the day of the week), checks that no feature sees the future, and fits LightGBM. The
main model is global (one model for both transformers), predicts levels and forecasts recursively. Four variants, fixed
before any score was seen, each change one choice: a standardised or a differenced target, the direct strategy (96
models, one per step), and one model per transformer. Conformal intervals come from the model's errors on the ten
windows before each origin. The maths covers gradient boosting with gradients and Hessians, why trees cannot
extrapolate, recursive against direct forecasts, and global against local models.

**What it shows.**

- On ETTh1 the global LightGBM is the most accurate model of Notebooks 02 to 04 (MASE 0.643, WQL 0.124), against
  0.882 for a model trained on ETTh1 alone. On ETTh2 the same global model scores 1.872, worse than seasonal naive
  (1.607) and than a model trained on ETTh2 alone (1.478). Pooling helps only when the series are alike.
- One design choice can move the score more than a change of model family: the target transform alone moves ETTh1's
  MASE from 0.64 to 1.16.
- Choosing a configuration on the test windows is leakage too, which is why all five variants are reported.
- The one-step loss favours persistence: about three quarters of the split gain goes to the last hour.
- Conformal intervals are only as good as their calibration windows. They cover 83% of the ETTh1 hours but under half
  of ETTh2's, where the forecast window's errors were larger than those of the ten windows before it.

**In the chapter:** the machine learning subsection and the questions on leakage.

### Notebook 04 · Neural forecasters

**What it does.** It trains four networks with neuralforecast, once (500 steps) on the first 11,520 hours of both
transformers, and forecasts the three windows with the weights fixed: N-BEATS in its interpretable form, N-HiTS, the
Temporal Fusion Transformer (TFT), which reads the six loads as past inputs and the calendar as known-future inputs, and
DeepAR, an LSTM that predicts a Student t distribution one hour at a time. The maths covers basis expansions,
multi-rate pooling, attention with variable selection, autoregressive sampling and the quantile loss. Section 6 looks
inside the models: the N-BEATS decomposition, TFT's variable weights and DeepAR's interval widths.

**What it shows.**

- N-HiTS is the best of the four on both transformers (MASE 0.66 and 1.03, WQL 0.126 and 0.105) after under 10
  seconds of CPU training. Its ETTh2 score is the best of the chapter.
- The N-BEATS forecast splits exactly into a level, a smooth trend and a daily wave, because its blocks may only draw
  polynomials and Fourier series.
- Covariates are not free accuracy. TFT leans on the oil temperature, two load columns and the hour of the day, yet
  scores behind N-HiTS, which sees only the temperature. Its intervals are the best calibrated of the four.
- Feeding back a point forecast discards uncertainty. DeepAR's intervals stay about 1.5 °C wide over 96 hours and cover
  27% of the ETTh1 hours and 12% of the ETTh2 hours, the same failure as Chronos-T5-Small beyond step 64.
- Separate quantile outputs can cross: a third or more of the N-BEATS hours have quantiles out of order. Sorting them
  is a cheap repair.
- One training run is one draw; the order of N-HiTS, N-BEATS and LightGBM on ETTh1 could change with another seed.

**In the chapter:** the deep learning subsection and the ETTh2 repeat of the Zoo.

### Notebook 05 · Point and probabilistic forecasts

**What it does.** It refits nothing. It reads every saved forecast of Notebooks 01 to 04, 20 forecasters on six
windows, and asks what each score measures. It covers which point forecast each point score rewards, proper scoring
rules, the pinball loss, WQL, CRPS and the interval score, calibration at several levels and quantile-rank (PIT)
histograms, sharpness against calibration, Diebold-Mariano tests with Newey-West lags, three exact forms of the sample
CRPS, and the quantile that a decision with unequal costs needs.

**What it shows.**

- A ranking belongs to its score. On ETTh1 the Spearman correlation between the rankings by sMAPE and by the 80%
  interval score is 0.64. The full-history AutoARIMA beats TFT on MASE (0.766 against 0.806), but TFT beats it on CRPS
  (1.408 against 1.444) and on the interval score (7.31 against 9.12).
- Each point score rewards a different forecast: MAE and MASE the median, RMSE and RMSSE the mean. sMAPE punishes a
  forecast that is too high less than one that is too low, so the biased DeepAR has a larger MAE than the naive rule on
  ETTh1 but a smaller sMAPE.
- Pooled over both transformers, nominal 80% intervals cover 91% of the hours for seasonal naive, 89% for the Zoo's
  AutoARIMA, 85% for TFT, 73% for the global N-HiTS, 66% for LightGBM, 43% for Chronos-T5-Small and 20% for DeepAR.
- Coverage at one level is not calibration: TBATS covers 82% at the 80% level but only 11% at the 20% level.
- The three exact CRPS forms agree to rounding error and reproduce Table 1.3; the nine-quantile version is 7% to 9%
  higher, so CRPS values from different sources cannot be compared directly.
- A decision reads one quantile. When a shortfall costs four times as much as an excess, the best plan is the 0.8
  quantile; planning there instead of at the median cuts the cost by 23% to 58% for every model except DeepAR. The best
  model for this decision, the global N-HiTS, is not the best on ETTh1 by MASE.
- Three windows rank models only roughly. Chronos-T5-Small's lead over seasonal naive on ETTh2 has p = 6e-13 if the
  hours are treated as independent, but p = 0.10 with a 96-hour Newey-West lag.

**In the chapter:** the section on point and probabilistic forecasts (quantiles and coverage, CRPS and WQL, decisions)
and the scoring of the Zoo.

### Notebook 06 · Benchmarks: GIFT-Eval and Monash

**What it does.** It has two parts. First it re-aggregates the published GIFT-Eval results of 24 models, pinned at
the upstream commit ba660bb, into one panorama: the statistical baselines, five deep models trained on each dataset and
the foundation models this book uses, over 97 configurations (23 datasets, seven domains, short, medium and long
horizons). It explains the geometric mean of ratios to seasonal naive, the overlap flag, the median ratio and the
breakdown by domain. Then it runs its own benchmark: seasonal naive, AutoETS, AutoTheta, AutoARIMA and zero-shot
Chronos-Bolt-Small on all 1,547 series of M4 hourly, Hospital and Tourism monthly.

**What it shows.**

- On GIFT-Eval the newest foundation models lead by a wide margin. Chronos-3-Small has a relative MASE of 0.651 and a
  relative WQL of 0.441 (56% below seasonal naive), and the lowest WQL in all seven domains. PatchTST, the best deep
  model trained per dataset, has 0.849 and 0.587; AutoARIMA, the best statistical model, 1.074 and 0.912.
- The generation of a model matters more than its family: the two oldest foundation models, Chronos-T5-Small and
  Lag-Llama, rank behind PatchTST and TFT.
- An average can be ruled by a few configurations. Five exploding quantile forecasts take AutoETS's relative WQL from
  1.613 to 7.489, so the median ratio and the domain breakdown are worth reading before any ranking.
- A zero-shot score on data the model was trained on is not evidence of zero-shot skill. Chronos-Bolt-Small leads on
  M4 hourly, which was in its training data (MASE 0.865 against 0.944 for AutoARIMA). On Hospital and Tourism, which
  it did not see, it is level with the statistical models: over those two its MASE ratio is 0.927, behind AutoETS
  (0.887) and level with AutoARIMA (0.918). On Tourism monthly seasonal naive has the best WQL of all five models.
- Zero-shot forecasting is cheap: one CPU forecasts every series of these datasets in seconds, an order of magnitude
  faster than fitting AutoETS or AutoARIMA to each series.

**In the chapter:** Table 1.2 (the GIFT-Eval panorama) and the Monash benchmark subsection.

### Notebook 07 · Scaling to thousands of series

**What it does.** It times five methods on nested subsets of 10, 30, 100, 300 and all 767 Hospital series: two local
models (AutoETS and AutoARIMA, one model per series), two global models (LightGBM on lag features and N-HiTS, one model
for all series) and one zero-shot model (Chronos-Bolt-Small, nothing to train). It fits the slope of time against the
number of series on a log-log plot, scores all five on the 767 series, tests whether a global model learns from more
series, and extrapolates the cost to 100,000 series.

**What it shows.**

- Local models cost time in proportion to the number of series: the slopes for AutoETS and AutoARIMA are close to 1.
  At 767 series they take about 11 and 37 seconds; at 100,000 series AutoARIMA would need more than an hour on four
  cores, with 100,000 models to refit, store and monitor.
- A global model's cost is set by its training budget, not by the number of series: N-HiTS trains in about five
  seconds whether it sees 10 series or 767, and leaves one model to maintain. LightGBM's slope is about 0.3.
- Chronos-Bolt-Small costs one forward pass per series (a slope close to 1, but under a second for all 767).
- On all 767 series AutoETS is the most accurate (MASE 0.770), with N-HiTS close (0.779), then Chronos-Bolt-Small
  (0.801), AutoARIMA (0.830) and LightGBM (0.833). The four models with intervals cover 79% to 82% of the held-out
  months at the 80% level.
- Global models improve as they see more series. On the same 10 series, N-HiTS goes from MASE 0.82 to 0.56 as its
  training set grows from 10 to 767 series, and ends ahead of AutoETS (0.60).
- Scale changes the question: with ten series the choice is about accuracy; with 100,000 it is also about compute,
  maintenance and how often the models can be refreshed.

**In the chapter:** Figure 1.4 and the section on where each family breaks down at scale.

## Datasets

| Dataset | Series | Frequency | Source and licence | Used in |
|---|---|---|---|---|
| ETTh1 | 7 columns, 17,420 hours | hourly | [ETDataset](https://github.com/zhouhaoyi/ETDataset) at a pinned commit, CC BY-ND 4.0 | 00 to 05 |
| ETTh2 | 7 columns, 17,420 hours | hourly | same as ETTh1 | 00 to 05 |
| M4 hourly | 414 | hourly | M4 competition, via [autogluon/chronos_datasets](https://huggingface.co/datasets/autogluon/chronos_datasets) | 00, 06 |
| Hospital | 767 | monthly | Monash archive, CC BY 4.0, same source | 00, 06, 07 |
| Tourism monthly | 366 | monthly | Monash archive, CC BY 4.0, same source | 00, 06 |

All five ship in `data/`, and the loaders in `src/ch01_forecasting/data.py` check their SHA-256 checksums on every load.
The appendix of the Chronos paper lists M4 hourly in the training data of Chronos and Chronos-Bolt, and ETT, Hospital
and Tourism among the datasets held out for zero-shot evaluation. Details and licences are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Environment

Every notebook uses one environment, [`requirements/env-ch01.txt`](requirements/env-ch01.txt). It keeps the model pins
of the original Forecasting Zoo run (statsforecast 2.1.1, neuralforecast 3.3.1, chronos-forecasting 2.3.2,
transformers 4.57.6, torch 2.15.0) and adds mlforecast 1.1.0, LightGBM 4.7.0 and statsmodels 0.15.0. It installs on
Python 3.12 (tested) and 3.13. Notebooks 00, 01 and 05 use only packages that Colab already has, so on Colab they install
nothing.

| Environment | Notebooks | Python | Colab runtime version |
|---|---|---|---|
| none (Colab's own packages) | 00, 01, 05 on Colab | 3.12 or 3.13 | Latest (default) |
| [`env-ch01`](requirements/env-ch01.txt) | 02, 03, 04, 06, 07; all eight on your computer; the tests | 3.12 (tested) or 3.13 | Latest (default) |
| [`requirements-models.txt`](requirements-models.txt) | the original Zoo rerun from the command line (see below) | 3.12 | not used on Colab |

## Running the notebooks on Google Colab

Every notebook runs on Colab's default runtime (*Latest*), on a CPU. You do not need to change anything under
*Runtime > Change runtime type*.

**From GitHub**

1. Open a notebook on GitHub and click the *Open in Colab* badge at its top.
2. Choose *Runtime > Run all*. The first cell clones the book's repository, moves into this chapter's folder and, for
   Notebooks 02, 03, 04, 06 and 07, installs `env-ch01` with [uv](https://docs.astral.sh/uv/), which takes a few
   minutes the first time.
3. If the first cell stops with `restarting the session`, the install replaced a package that Colab had already
   loaded, such as numpy. Wait until the session is back (a few seconds) and choose *Runtime > Run all* again. This
   happens at most once per runtime.
4. The first cell has worked when its last line starts with `chapter folder:` and shows the Python version. A warning
   that the secret `HF_TOKEN` does not exist in your Colab secrets is harmless: no model in this chapter needs a token.

Each notebook opens in its own Colab runtime, so each one repeats these steps. What a notebook writes stays in that
runtime and is deleted when the runtime ends; download anything you want to keep.

**From your own copy on Google Drive**

1. Upload the `Chapter01_Forecasting_Landscape` folder to My Drive and wait until Drive reports the upload complete.
   If you created `.venv-*` folders on your computer, leave them out. Keep only one copy of the folder in My Drive.
2. In Drive, double-click a notebook and open it with Google Colaboratory.
3. Choose *Runtime > Run all* and allow access to your Drive when asked. If the chapter folder on GitHub does not yet
   have these notebooks, the first cell searches My Drive for a folder named exactly `Chapter01_Forecasting_Landscape`
   (up to six folders deep). To use your Drive copy even when GitHub has the chapter, set `DRIVE_COPY` in the first
   cell to the folder's path, for example `DRIVE_COPY = "/content/drive/MyDrive/Chapter01_Forecasting_Landscape"`.
4. If the Drive sign-in fails (for example with `credential propagation was unsuccessful`), run the first cell again
   and, in the sign-in window, choose the account that owns the folder and allow every permission it lists. If it
   still fails, open the Files panel on the left (folder icon), click *Mount Drive*, wait for the `drive` folder to
   appear, then choose *Runtime > Run all*: the first cell then uses that connection and skips the sign-in.
5. Steps 3 and 4 of *From GitHub* apply from here. The notebooks copy the folder to `/content/book` and write into that
   copy, not into your Drive folder.

## Running the notebooks on your own computer (Cursor, VS Code or Jupyter)

With [uv](https://docs.astral.sh/uv/), create the environment once from this folder:

```bash
uv venv .venv-ch01 -p 3.12
uv pip install -p .venv-ch01 -r requirements/env-ch01.txt
```

or, with plain Python, `python3.12 -m venv .venv-ch01` and `pip install -r requirements/env-ch01.txt`. Open this
folder in your editor, choose the `.venv-ch01` kernel and run all cells.

The notebooks can run in any order. Each one saves a short summary to `results/nbNN_*.json`, and Notebooks 02 to 04
also save their forecasts (`results/nb02_forecasts.csv` and so on), which Notebook 05 reads together with the Zoo's
samples. The folder ships all of them, so Notebook 05 runs on its own; run it after 02 to 04 to see the numbers from
your own machine. The models use fixed seeds; on the machine they were run on, a second run gave the same forecasts.
Run times, and the timings that Notebooks 06 and 07 print, depend on the machine.

## The code listings of the chapter

The short listings printed in the chapter are in [`chapter_listings/`](chapter_listings/): `nhits.py` and
`chronos.py` are the N-HiTS and Chronos excerpts of the Zoo, whose complete code is in
`src/ch01_forecasting/run_zoo.py`. The lag-feature example is `scripts/feature_example.py`, and the CRPS used in
Table 1.3 is in `src/ch01_forecasting/metrics.py`.

## The figures and tables of the chapter

The chapter's figures are in `figures/` as PDF and PNG files. The Zoo's forecast figure is drawn from the stored
samples; the decomposition, stationarity, learning-regime and uncertainty figures are teaching illustrations drawn
from synthetic series, with their parameters and seed in `figures/manifest.json`. To redraw them into a new folder:

```bash
python scripts/make_teaching_figures.py --output-dir runs/teaching-figures
```

Table 1.3 is `results/metrics.csv` (and `results/zoo_table.tex`); Notebook 01 rebuilds it with the MASE and WQL
columns from the stored samples. The GIFT-Eval panorama comes from Notebook 06.

## The Forecasting Zoo: settings and rerun

| Item | Value |
|---|---|
| Target | ETTh1 `OT`, oil temperature in degrees Celsius, hourly |
| Origins | hours 11520, 11616 and 11712; three non-overlapping 96-hour windows, 288 scored hours |
| Split | the Informer split ends 8640 / 11520 / 14400 (fixed 30-day months) |
| Seasonal naive | repeats the last 24 hours before each origin; one path, so its CRPS equals its MAE |
| AutoARIMA | refitted on all hours before each origin; season 24; bounded stepwise search; Normal intervals sampled for scoring |
| N-HiTS (Normal) | input 192 hours; trained on the hours before 8640 for 200 steps, validated up to 11520; weights frozen for the forecasts |
| Chronos-T5-Small | pinned `amazon/chronos-t5-small`, 512-hour context, 128 samples; native 64-step horizon extended to 96 by feeding back the median |

| Model | MAE | sMAPE (%) | MASE | CRPS | WQL | 80% coverage (%) | 80% width (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seasonal naive (24 h) | 2.287 | 23.11 | 0.954 | 2.287 | 0.235 | | |
| AutoARIMA | 1.837 | 18.96 | 0.766 | 1.330 | 0.146 | 95.14 | 8.672 |
| N-HiTS (Normal) | 2.021 | 20.75 | 0.843 | 1.364 | 0.152 | 81.25 | 6.587 |
| Chronos-T5-Small | 2.209 | 22.91 | 0.921 | 1.754 | 0.191 | 33.68 | 2.600 |

MASE divides the MAE by the in-sample error of the 24-hour seasonal naive rule over all hours before each origin; WQL
is the weighted quantile loss over nine quantiles, as in Chapter 4. Coverage describes these windows only. The models
use different training regimes and history lengths, so this is a teaching comparison, not a tuned benchmark.

The default path of Notebook 01 reads the stored samples and needs no download. To rerun the three models from the
command line, use a separate Python 3.12 environment as described in [MODEL_ENVIRONMENT.md](MODEL_ENVIRONMENT.md):

```bash
python scripts/run_zoo.py --models all
python scripts/run_zoo.py --models all --dataset ETTh2
```

Each run writes a new `runs/zoo_<timestamp>_<id>/` folder with its own results, figures and manifest; it never
overwrites the stored results. `--models arima`, `--models nhits` or `--models chronos` runs one model, and
`--output-dir runs/my-experiment` names the folder (it must be new or empty). `--max-steps` changes the N-HiTS training
budget and therefore the experiment. The command printed in the first edition of the chapter, `python code/run_zoo.py
--models all`, still works.

Read-only checks of the stored results:

```bash
python scripts/rebuild_results.py
python scripts/metrics.py
python scripts/seasonal_naive.py
python scripts/gift_reference.py
```

## What is stored where

| Path | Contents |
|---|---|
| `00_` to `07_*.ipynb` | The eight notebooks, saved with their outputs |
| `src/ch01_forecasting/` | Shared code: `data.py` (loaders and checksums), `scores.py` (MASE, RMSSE, WQL, CRPS, coverage, Diebold-Mariano), `report.py` (tables and plots), `statistical.py`, `boosting.py`, `neural.py`, `evaluate.py`, `benchmarks.py`, `scaling.py`, and the Zoo's `run_zoo.py` |
| `data/` | ETTh1 and ETTh2 CSVs and, in `monash/`, the three Monash parquet files, all unchanged from their sources |
| `results/` | The Zoo's samples, forecasts and scores (`results/etth2/` for ETTh2); `nbNN_*.json` summaries and `nb02` to `nb04` forecasts; `gift_ba660bb/`, the GIFT-Eval files of Notebook 06 with their checksums |
| `figures/` | The chapter's figures (PDF and PNG) and their manifest |
| `chapter_listings/` | The code listings printed in the chapter |
| `scripts/`, `code/` | Command-line entry points; `code/run_zoo.py` keeps the command printed in the first edition |
| `requirements/`, `requirements-*.txt`, `lock/` | The notebook environment, the Zoo's model and inspection environments, and their resolved versions |
| `tests/` | Offline checks of the scores, the data, the stored results and the notebooks |
| `licenses/`, `THIRD_PARTY_NOTICES.md` | Licences and sources of the data, the GIFT-Eval files and the model weights |
| `runs/` | New experiments and regenerated outputs; ignored by git |

## Tests

The tests need no model and no network. In the `env-ch01` environment, from this folder:

```bash
python -m pytest -q
```

They check the scores against hand-computed cases, the data checksums and splits, the GIFT-Eval files and panorama,
the stored forecasts and summaries, that each notebook's first cell finds the chapter folder, that every notebook is
saved executed without errors, and that the maths in the notebooks uses only commands that every Markdown viewer draws.

## Licences and sources

The code follows the repository's MIT licence. The data, the GIFT-Eval result files and the model weights keep their
own licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). `references.bib` holds the chapter's bibliography.
