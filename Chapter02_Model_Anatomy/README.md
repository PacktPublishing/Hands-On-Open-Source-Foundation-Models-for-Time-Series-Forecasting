# Chapter 2 · Anatomy of Time Series Foundation Models

Code for *Hands-On Open-Source Foundation Models for Time Series Forecasting* (Packt), Chapter 2.

The chapter opens up time series foundation models and finds the same six stages inside all of them: scale the
series, turn it into tokens, embed the tokens, mix them, turn the result into a forecast distribution with an output
head, then unscale and decode it. It follows one hourly reading of transformer oil temperature from the ETTh1
dataset through Chronos-T5-Small, classifies 22 models by the choices they make at each stage, and ends with a
shortlist of designs to test. Chapter 3 then runs 23 of these models on real data without any training.

This folder holds the 14 notebooks behind the chapter. They open 22 models from first principles:

- **Notebook 00** builds every stage by hand with NumPy and PyTorch, with no checkpoint.
- **Notebook 01** is the chapter's lab: it traces one Chronos-T5-Small forecast from readings to token IDs,
  attention weights and sample paths, and puts it beside Lag-Llama's Student-t forecast.
- **Notebooks 02 to 11** open 21 of the 23 checkpoints that Chapter 3 compares, one family at a time. Each one
  attaches hooks to the released code, follows the same 512-hour window of ETTh1 through the network, rebuilds the
  main steps by hand, checks the rebuild against the library and ends with the design choices that set the model
  apart.
- **Notebook 12** puts the measurements of all 21 checkpoints side by side.

TabPFN-TS, a tabular model, and the small Timestral, which shares the design of the large one, are left out. Start
with Notebook 00 and then Notebook 01. No notebook needs a GPU.

## Notebooks and the chapter sections they support

| Notebook | Models | Sections of Chapter 2 | Environment | Colab runtime version | Time on a laptop CPU |
|---|---|---|---|---|---|
| [00 · Building blocks from scratch](00_Building_Blocks_From_Scratch.ipynb) | Scaling, patches, attention and output heads, built by hand | Turning a series into tokens; Mixing tokens; Probabilistic output heads | none on Colab; locally any, for example env-core | Latest (default) | seconds |
| [01 · Dissecting Chronos](01_Dissecting_Chronos.ipynb) | Chronos-T5-Small, with Lag-Llama and Moirai-1.0-R-small for comparison | How a time series foundation model turns a history into a forecast; Lab: tracing a Chronos forecast through the network on ETTh1 | none on Colab; locally inspect | Latest (default) | under a minute |
| [02 · Inside Chronos-Bolt and Chronos-2](02_Inside_Chronos_Bolt_and_Chronos_2.ipynb) | Chronos-Bolt, Chronos-2 | Probabilistic output heads; Key insights | env-core | Latest (default) | under a minute |
| [03 · Inside TimesFM](03_Inside_TimesFM.ipynb) | TimesFM-2.5, TimesFM-3 | Classifying 22 foundation models | env-core | Latest (default) | under a minute |
| [04 · Inside TiRex and FlowState](04_Inside_TiRex_and_FlowState.ipynb) | TiRex, TiRex-2, FlowState | Mixing without attention; Probabilistic output heads | env-core | Latest (default) | about a minute |
| [05 · Inside TTM and PatchTST-FM](05_Inside_TTM_and_PatchTST_FM.ipynb) | TTM-r2, PatchTST-FM | Mixing without attention | env-core | Latest (default) | under a minute |
| [06 · Inside Timestral and t0](06_Inside_Timestral_and_t0.ipynb) | Timestral, t0 | Classifying 22 foundation models | env-core | Latest (default) | under a minute |
| [07 · Inside Moirai](07_Inside_Moirai.ipynb) | Moirai-1.1, Moirai-MoE, Moirai-2.0 | Patches as tokens; Design choices that vary within a pattern | env-moirai | 2026.07 (Python 3.12) | about a minute |
| [08a · Inside Toto 1](08a_Inside_Toto_1.ipynb) | Toto-1.0 | Classifying 22 foundation models | env-toto1 | 2026.07 (Python 3.12) | about two minutes |
| [08b · Inside Toto 2](08b_Inside_Toto_2.ipynb) | Toto-2.0 | Classifying 22 foundation models | env-toto2 | Latest (default) | under a minute |
| [09 · Inside Timer, Sundial and Time-MoE](09_Inside_Timer_Sundial_TimeMoE.ipynb) | Timer, Sundial, Time-MoE | The transformer block and its activation functions | env-thuml | 2026.07 (Python 3.12) | about a minute |
| [10 · Inside Kairos](10_Inside_Kairos.ipynb) | Kairos | Design choices that vary within a pattern | env-kairos | Latest (default) | under a minute |
| [11 · Inside Lag-Llama](11_Inside_Lag_Llama.ipynb) | Lag-Llama | Lab; Design choices that vary within a pattern; Key insights | env-lagllama | 2026.07 (Python 3.12) | about three minutes |
| [12 · Innovation map](12_Innovation_Map.ipynb) | All 21 checkpoints side by side | Six representative designs measured side by side (Table 2.2); Key insights | none on Colab; locally any, for example env-core | Latest (default) | seconds |

Every notebook from 02 to 12 reads the same window of ETTh1: oil temperature (`OT`) with 512 hours of context that
end at 2017-10-23 23:00, the cutoff of Notebook 01, and a forecast of the next 96 hours. Where a model accepts
covariates, the six load columns are past-only covariates and the hour of day is known in advance. The scores these
notebooks print come from this one window, so they show how a design behaves, not which model is better. Chapter 3
compares the models on the book's datasets.

The times assume that the model weights are already cached; the first run also downloads them from Hugging Face.

## Environments

The model packages cannot all live in one environment, so Notebooks 02 to 11 use the seven environments in
`requirements/`. They carry the same pins as the environments of Chapter 3 with the same names, so an environment
you built for Chapter 3 works here too. Every file in `requirements/` is pinned, and `requirements/lock/` lists every
package version of the environments these notebooks were last run in.

| Environment | Notebooks | Python | Colab runtime version | Extra install after the requirements file |
|---|---|---|---|---|
| none (Colab's own packages) | 00, 01, 12 on Colab | 3.12 or 3.13 | Latest (default) | none |
| [`requirements-inspect.txt`](requirements-inspect.txt) | 01 on your computer; the figure scripts | 3.12 (tested) | not used on Colab | none |
| [`env-core`](requirements/env-core.txt) | 02 to 06; 00 and 12 on your computer; the code listings | 3.12 (tested) or 3.13 | Latest (default) | none |
| [`env-moirai`](requirements/env-moirai.txt) | 07 | 3.12 only | 2026.07 | none |
| [`env-toto1`](requirements/env-toto1.txt) | 08a | 3.12 only | 2026.07 | `uv pip install --no-deps toto-ts==0.2.0` |
| [`env-toto2`](requirements/env-toto2.txt) | 08b | 3.12 (tested) or 3.13 | Latest (default) | none |
| [`env-thuml`](requirements/env-thuml.txt) | 09 | 3.12 only | 2026.07 | none |
| [`env-kairos`](requirements/env-kairos.txt) | 10 | 3.12 (tested) or 3.13 | Latest (default) | `uv pip install "git+https://github.com/foundation-model-research/Kairos@16eb4b9"` |
| [`env-lagllama`](requirements/env-lagllama.txt) | 11 | 3.12 only | 2026.07 | `uv pip install --no-deps "git+https://github.com/time-series-foundation-models/lag-llama@df7531a"` |

Two more files rerun the models of Notebook 01 (see *Rerun the lab's models* below):
[`requirements-chronos.txt`](requirements-chronos.txt) and [`requirements-lag.txt`](requirements-lag.txt).

## Running the notebooks on Google Colab

**Before you start: the runtime version.** Colab's default runtime (*Latest*) has Python 3.13. Notebooks 07, 08a,
09 and 11 need Python 3.12, because their environments pin packages that have no builds for Python 3.13. Before you
run one of them, choose *Runtime > Change runtime type*, set *Runtime version* to 2026.07 (Python 3.12.13) and choose
*Save*. Connecting to a past runtime version takes two to three minutes instead of a few seconds. If you forget, the
notebook's first cell stops and tells you. Every other notebook runs on the default runtime. Colab keeps a past
runtime version for one year after its release; if 2026.07 is no longer offered, pick the newest version with Python
3.12 from [Colab's list of past runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).

**From GitHub**

1. Open a notebook on GitHub and click the *Open in Colab* badge at its top.
2. For Notebooks 07, 08a, 09 and 11, set the runtime version to 2026.07 as described above. A CPU runtime is enough
   for every notebook.
3. Choose *Runtime > Run all*. The first cell clones the book's repository, moves into this chapter's folder and
   installs the notebook's environment with [uv](https://docs.astral.sh/uv/), which takes a few minutes the first
   time. Notebooks 00, 01 and 12 install nothing.
4. If the first cell stops with `restarting the session`, the install replaced a package that Colab had already
   loaded, such as numpy. Wait until the session is back (a few seconds) and choose *Runtime > Run all* again. This
   happens at most once per runtime; the second time, the first cell finishes quickly. Notebook 07 also replaces
   Colab's torch with torch 2.4.1, which Moirai's package needs, so its first install takes a few minutes longer.
5. In Notebooks 00 and 02 to 12, the first cell has worked when its last line starts with `chapter folder:` and shows
   the Python version you expect. A warning that the secret `HF_TOKEN` does not exist in your Colab secrets is
   harmless: no model in this chapter needs a token.

Each notebook opens in its own Colab runtime, so each one repeats steps 2 to 5. What a notebook writes stays in that
runtime and is deleted when the runtime ends; download anything you want to keep.

**From your own copy on Google Drive**

1. Upload the `Chapter02_Model_Anatomy` folder to My Drive and wait until Drive reports the upload complete. If you
   created `.venv-*` folders on your computer, leave them out. Keep only one copy of the folder in My Drive.
2. In Drive, double-click a notebook and open it with Google Colaboratory.
3. Choose *Runtime > Run all* and allow access to your Drive when asked. If the chapter is not on GitHub, the first
   cell searches My Drive for a folder named exactly `Chapter02_Model_Anatomy` (up to six folders deep). To use your
   Drive copy even when GitHub has the chapter, set `DRIVE_COPY` in the first cell of Notebooks 00 and 02 to 12 to
   the folder's path, for example `DRIVE_COPY = "/content/drive/MyDrive/Chapter02_Model_Anatomy"`.
4. If the Drive sign-in fails (for example with `credential propagation was unsuccessful`), run the first cell again
   and, in the sign-in window, choose the account that owns the folder and allow every permission it lists. If it
   still fails, open the Files panel on the left (folder icon), click *Mount Drive*, wait for the `drive` folder to
   appear, then choose *Runtime > Run all*: the first cell then uses that connection and skips the sign-in.
5. Steps 2, 4 and 5 of *From GitHub* apply from here. Notebooks 00 and 02 to 12 copy the folder to `/content/book`
   and write into that copy, not into your Drive folder.

## Running the notebooks on your own computer (Cursor, VS Code or Jupyter)

With [uv](https://docs.astral.sh/uv/), create the environment of the notebook you want from this folder, for
example:

```bash
uv venv .venv-core -p 3.12
uv pip install -p .venv-core -r requirements/env-core.txt
```

then run the extra install from the table above if the environment has one, for example:

```bash
uv pip install -p .venv-toto1 --no-deps toto-ts==0.2.0
uv pip install -p .venv-kairos "git+https://github.com/foundation-model-research/Kairos@16eb4b9"
uv pip install -p .venv-lagllama --no-deps "git+https://github.com/time-series-foundation-models/lag-llama@df7531a"
```

For Notebook 01 and the figure scripts, the small inspection environment is enough:

```bash
uv venv .venv-inspect -p 3.12
uv pip install -p .venv-inspect -r requirements-inspect.txt
```

Open this folder in your editor, select the matching kernel (`.venv-inspect` for 01, `.venv-core` for 02 to 06,
`.venv-moirai` for 07, and so on) and run all cells. Ordinary Python virtual environments and pip also work.

The notebooks are independent and can run in any order. Notebooks 02 to 11 each save a short summary per model to
`results/inside/<model>.json` (parameters by part, tokens, passes, time, the forecast and its one-window scores), and
Notebook 12 reads those 21 files. The folder ships them, so Notebook 12 runs on its own; run it last to see the
numbers from your own machine. The architecture figures in `figures/architectures/` are the explainers of Chapter 3's
notebooks, and the helpers the notebooks share are in `src/inside/`.

## The code listings of the chapter

Every code listing printed in the chapter is in [`chapter_listings/`](chapter_listings/) and prints what the book
shows. Run them from this folder:

| File | Section of Chapter 2 | Environment |
|---|---|---|
| [`causal_attention.py`](chapter_listings/causal_attention.py) | Attention: queries, keys, values and masks | env-core (or any environment with torch) |
| [`pinball_loss.py`](chapter_listings/pinball_loss.py) | Quantile heads: percentiles from the pinball loss | env-core (or any environment with torch) |
| [`path_dependence.py`](chapter_listings/path_dependence.py) | Sample paths and the chance of crossing a threshold | any environment with NumPy |
| [`trace_tokens.py`](chapter_listings/trace_tokens.py) | Tracing the tokeniser from readings to token IDs | env-core or requirements-chronos.txt (downloads Chronos-T5-Small once) |

```bash
python chapter_listings/causal_attention.py
```

## The figures and tables of the chapter

The eight figures are in `figures/` as PDF and PNG files. They are drawn from the stored results, so no script loads
a model. To redraw all eight into a new folder:

```bash
python src/make_figures.py --out runs/figures
```

| Figure | File in `figures/` | Script in `src/` | Data |
|---|---|---|---|
| 2.1 Six stages of a forecast with Chronos-T5-Small | `anatomy_overview` | `anatomy_figure.py` | `results/chronos/` |
| 2.2 Milestones in time series foundation models | `model_timeline` | `model_timeline.py` | dates and sources in the script |
| 2.3 One context at two patch lengths | `patches` | `patch_lab.py` | `results/moirai/` |
| 2.4 A transformer block | `transformer_block` | `transformer_block.py` | none (a diagram) |
| 2.5 Two predictive densities with the same mean and variance | `head_choices` | `head_examples.py` | none (a worked example) |
| 2.6 Two arrangements of the same 128 sample paths | `path_dependence` | `path_dependence.py` | `results/chronos/samples.npy` |
| 2.7 Encoder self-attention of Chronos-T5-Small | `encoder_attention` | `attention_figure.py` | `results/chronos/attention.npz` |
| 2.8 Forecast bands of Chronos-T5-Small and Lag-Llama | `head_comparison` (and `head_comparison.csv`) | `compare_heads.py` | `results/chronos/`, `results/lag/` |

Each script also runs on its own, for example `python src/path_dependence.py --out runs/paths`. The tables come from
the notebooks: Table 2.1 (22 models by architectural pattern) from Notebooks 01 to 12; Table 2.2 (six designs
measured side by side) from Notebook 12; Table 2.3 (design choices within a pattern) from the notebooks it names;
and Table 2.4 (coverage of the Forecasting Zoo's 80% intervals) from the last section of Notebook 01, which
`tests/test_recorded_lab.py` checks as well. Tables 2.5 and 2.6 summarise the chapter and need no code.

## The settings of the lab

| Item | Value |
|---|---|
| Target and units | ETTh1 OT, degrees Celsius, hourly |
| Information cutoff | Last measured target 2017-10-23 23:00. First unseen row index 11520, timestamp 2017-10-24 00:00 |
| Observed targets | Previous 128 hours for each model |
| Forecast output | 128 paths × 12 hours per model, seed 20261120 |
| Chronos | Original T5-Small with top-k 50, top-p 1, temperature 1, eager attention in evaluation mode |
| Lag-Llama | Frozen released checkpoint, known calendar features, 84 lag offsets, robust scaling, observed history limited to 128 values. Older lag inputs padded by the upstream splitter |
| Moirai | 1.0-R-small learned embeddings before attention, at patch lengths 8, 16, 32, 64 and 128. Output width 384 |
| Quantiles | NumPy linear interpolation across sample paths at each lead |
| Interpretation | One forecast origin, to look inside the models. The protocol differs from Chapter 1's 96-hour comparison |

## Rerun the lab's models

The lab's stored results came from CPU runs of the two models in Notebook 01. They use different numerical and
forecasting libraries, so give each its own environment. These commands target Linux CPU and Python 3.12; on another
operating system choose the PyTorch build for that platform. New environments need internet access for software and
checkpoints.

```bash
uv venv .venv-chronos -p 3.12
uv pip install -p .venv-chronos -r requirements-chronos.txt --torch-backend cpu
uv run --no-project --python .venv-chronos python src/chronos_lab.py --output-dir runs/my-results/chronos
uv run --no-project --python .venv-chronos python src/midnight_probs.py --out runs/my-results/chronos/midnight_probs.csv

uv venv .venv-lag -p 3.12
uv pip install -p .venv-lag -r requirements-lag.txt --torch-backend cpu
uv run --no-project --python .venv-lag python src/lag_lab.py --output runs/my-results/lag
```

Alternatively, activate the environment and use the same `python src/...` command. If Hugging Face cannot be
reached, the Chronos scripts accept a local pinned snapshot through `--checkpoint-dir` and the Lag-Llama script a
local `--checkpoint` file. The scripts check the checksums of the weights and of the data. Compare your outputs with
the stored ones with `python src/compare_heads.py --results runs/my-results --out runs/my-comparison`.

To recompute the Moirai input projections from the weights, install `safetensors==0.6.2` in the inspection
environment, download the exact [Moirai-1.0-R-small weights](https://huggingface.co/Salesforce/moirai-1.0-R-small/resolve/f5bd5d01f0d67de856107d43abdd637380aae0a3/model.safetensors),
then run `python src/patch_lab.py --weights /path/to/model.safetensors --output-dir runs/moirai-new`. The script
standardises the input and applies the learned projection for each patch size.

The runs are on CPU. Repeating Lag-Llama in a fresh environment reproduced the stored samples and conditional
parameters exactly on the tested machine. Floating-point libraries, samplers and devices can change the numbers of
a new run slightly.

## What is stored where

| Path | Contents |
|---|---|
| `chapter_listings/` | The four code listings printed in the chapter |
| `results/chapter01/` | The original 96-hour Chronos-T5-Small forecasts from the three Forecasting Zoo origins of Chapter 1 |
| `results/chronos/` | Token trace, attention matrices, the probabilities for the first forecast hour, samples, quantiles, the attention figure and the run manifest |
| `results/lag/` | Samples, quantiles, first-step Student-t parameters in degrees Celsius and the run manifest |
| `results/moirai/` | Learned input embeddings at five patch lengths, with the checkpoint and projection details |
| `results/inside/` | One summary per checkpoint from Notebooks 02 to 11, read by Notebook 12 |
| `figures/` | The chapter's eight figures (PDF and PNG), the comparison CSV and, in `architectures/`, the model explainers |
| `data/` | The original ETTh1 CSV and its source and checksum |
| `src/` | The lab scripts, the figure scripts and, in `inside/`, the helpers of Notebooks 00 and 02 to 12 |
| `requirements/` | The seven notebook environments and their lock files |
| `tests/` | Offline checks of the stored results, the notebooks' maths and the code listings |
| `licenses/` | The data notice and the upstream dataset licence |

## Tests

The tests need no model and no network:

```bash
python -m pytest tests
```

`tests/test_recorded_lab.py` checks the stored lab results against the data, `tests/test_notebook_maths.py` checks
the maths in the notebooks' text, and `tests/test_chapter_listings.py` runs the code listings and compares what they
print with the book. The listing that loads Chronos runs only when `CH2_TEST_CHECKPOINT=1` is set.

## Sources and licences

- The file `results/chapter01/chronos_t5_small_forecasts.csv` is a byte-for-byte copy of
  `Chapter01_Forecasting_Landscape/results/chronos_t5_small_forecasts.csv` in the book's Chapter 1 folder. Its
  SHA-256 is `1867c308c38f17c15212eba4abeac32ee1e9f36ce542b8e0b141e964ee5edce5`.
- The chapter's code is under the repository's MIT licence in `LICENSE`.
- The unchanged ETTh1 data are by Haoyi Zhou and the ETDataset contributors. See the
  [pinned dataset](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07),
  `data/data_source.json` and `licenses/ETDataset_LICENSE.txt` (CC BY-ND 4.0). The scripts slice the CSV in memory.
- The Chronos and Lag-Llama checkpoint cards list Apache 2.0. The Moirai-1.0-R-small checkpoint card lists
  **CC BY-NC 4.0**; the matrices in `results/moirai/` are computed activations, and the licence matters when you
  choose a model for a commercial service. The licences of the checkpoints that Notebooks 02 to 11 open are listed in
  the README of `Chapter03_Zero_Shot_Forecasting`. This folder distributes no model weights.
  [Chronos checkpoint](https://huggingface.co/amazon/chronos-t5-small/tree/a971ba21945c4f1796b17a91fe69214b5f4ad472) ·
  [Lag-Llama checkpoint](https://huggingface.co/time-series-foundation-models/Lag-Llama/tree/72dcfc29da106acfe38250a60f4ae29d1e56a3d9) ·
  [Moirai checkpoint](https://huggingface.co/Salesforce/moirai-1.0-R-small/tree/f5bd5d01f0d67de856107d43abdd637380aae0a3)
