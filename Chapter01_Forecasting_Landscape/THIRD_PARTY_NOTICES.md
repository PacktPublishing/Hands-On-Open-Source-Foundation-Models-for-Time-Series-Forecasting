# Sources and separate licences

The chapter's code follows the Packt repository's MIT licence, reproduced in
`LICENSE`. This does not relicense third-party datasets, benchmark files or
checkpoint weights.

## ETTh1 and ETTh2

- Provider: Haoyi Zhou and the ETDataset/Informer contributors.
- Source: <https://github.com/zhouhaoyi/ETDataset>.
- Frozen revision: `1d16c8f4f943005d613b5bc962e9eeb06058cf07`.
- Original paths: `ETT-small/ETTh1.csv` and `ETT-small/ETTh2.csv`.
- Included copies: `data/ETTh1.csv` and `data/ETTh2.csv`, distributed without changing the source bytes.
- SHA-256: `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066` (ETTh1) and
  `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` (ETTh2).
- Licence: Creative Commons Attribution-NoDerivatives 4.0 International;
  full text in `licenses/ETDataset_LICENSE.txt`.
- Source citation: Zhou et al., "Informer: Beyond Efficient Transformer for Long
  Sequence Time-Series Forecasting," AAAI 2021; see `references.bib`.

Column selection and timestamp parsing happen in memory. The source CSVs
remain unchanged. Forecasts, scores and the experimental figures are outputs of
the chapter's code. Dataset source metadata is kept in `results/data_source.json`.

## Monash datasets: Hospital, Tourism monthly and M4 hourly (Notebooks 00, 06 and 07)

- Copies used: the parquet files of the Hugging Face dataset
  <https://huggingface.co/datasets/autogluon/chronos_datasets> at revision
  `eeecad0b82a8c237e212ce6f8d1abecb513e2cec` (configurations `monash_hospital`,
  `monash_tourism_monthly` and `m4_hourly`), distributed without changing their bytes in `data/monash/`.
  Their SHA-256 checksums are in `src/ch01_forecasting/data.py`, which checks them on every load.
- Hospital and Tourism monthly: from the Monash Time Series Forecasting Archive
  (<https://zenodo.org/communities/forecasting>), licensed under Creative Commons Attribution 4.0
  International (CC BY 4.0), as the dataset card records.
- M4 hourly: the hourly series of the M4 competition, published by its organisers in
  <https://github.com/Mcompetitions/M4-methods> without a stated licence. The dataset card gives no licence
  for this configuration; the Monash archive distributes the same series on Zenodo under CC BY 4.0.
- Citations: Godahewa et al., "Monash Time Series Forecasting Archive," NeurIPS Datasets and Benchmarks
  2021; Makridakis, Spiliotis and Assimakopoulos, "The M4 Competition: 100,000 time series and 61
  forecasting methods," International Journal of Forecasting 36(1), 2020; Athanasopoulos et al., "The
  tourism forecasting competition," International Journal of Forecasting 27(3), 2011.

## GIFT-Eval published results (Notebook 06)

- Provider: Salesforce AI Research and GIFT-Eval contributors.
- Source: <https://github.com/SalesforceAIResearch/gift-eval>.
- Frozen revision: `ba660bb5c2a51e4a823b1fce8ac4b413224f4c55` (18 December 2026).
- Included files: the published `all_results.csv` and `config.json` of 24 models under
  `results/gift_ba660bb/`, with their bytes preserved and their SHA-256 checksums in
  `results/gift_ba660bb/SHA256SUMS`.
- Licence: Apache License 2.0; full upstream notice in `licenses/GIFT-Eval_LICENSE.txt`.

Notebook 06 re-aggregates these published scores (geometric mean of ratios to
seasonal naive over 97 configurations). It does not rerun any GIFT-Eval model,
and the overlap flags are the submitters' own statements, copied as metadata.

## GIFT-Eval four-model snapshot (the first edition of the GIFT table, `scripts/gift_reference.py`)

- Provider: Salesforce AI Research and GIFT-Eval contributors.
- Source: <https://github.com/SalesforceAIResearch/gift-eval>.
- Frozen revision: `0b57dd6937eb9a69a3ae771f73ab36188bb33e47`.
- Included files: four published `all_results.csv` files and their `config.json`
  files under `results/gift_reference_sources/`, preserving their bytes.
- Licence: Apache License 2.0; full upstream notice in
  `licenses/GIFT-Eval_LICENSE.txt`.
- Individual source URLs and SHA-256 checksums are recorded in
  `results/gift_reference_manifest.json`.

`gift_reference.csv` is a chapter-generated reaggregation. It is not an original
GIFT model rerun, a current leaderboard, or an independently verified statement
about pretraining exposure. Upstream overlap flags are copied as metadata.

## Chronos-T5-Small

- Checkpoint: <https://huggingface.co/amazon/chronos-t5-small>.
- Frozen revision: `a971ba21945c4f1796b17a91fe69214b5f4ad472`.
- Model-card licence metadata: Apache License 2.0, preserved in
  `licenses/chronos_weight_metadata.txt`.
- Implementation: <https://github.com/amazon-science/chronos-forecasting>.

Weights are not bundled. The full experiment downloads them through the upstream
library. The experiment uses original Chronos-T5-Small, not Chronos-Bolt or
Chronos-2. The Chronos paper (arXiv:2403.07815, appendix) lists ETT (hourly)
among the datasets held out of training for zero-shot evaluation; we cannot check
this independently.

## Chronos-Bolt-Small (Notebooks 06 and 07)

- Checkpoint: <https://huggingface.co/amazon/chronos-bolt-small>.
- Frozen revision: `a910a04544e1ca518777f0ebc30f0ca2a0ea08bb`.
- Model-card licence: Apache License 2.0.
- Weights are not bundled; the notebooks download them on first use. The same
  appendix lists M4 (hourly) in the training data of Chronos and Hospital and
  Tourism (monthly) among the zero-shot datasets; Notebook 06 flags this.

## Installed software and original teaching material

StatsForecast, MLForecast, LightGBM, NeuralForecast, Chronos, PyTorch, and other dependencies are
installed from their respective distributions and retain their own licences.
This archive does not vendor their implementation or pretrained weights.

The chapter's synthetic/conceptual illustrations are generated by original
Python code. The Forecasting Zoo plot uses the retained measured outputs. No
figures or text from the supplied reference books are redistributed here.
