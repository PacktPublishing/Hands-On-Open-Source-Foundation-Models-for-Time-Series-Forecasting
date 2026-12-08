# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Write the chapter's two results tables, Tables 4.2 and 4.3 of the book, from the stored results.

Run from the chapter folder in the env-ft-core environment (a few seconds; nothing trains, and Chapter 3's folder
must sit beside this one):

    python scripts/make_chapter_tables.py

It writes

    results/tables/table_ch04_chapter_models_datasets.csv   Table 4.2: test MASE of the eight models on the six
                                                            datasets, zero-shot and as deployed, with the strategy
                                                            that the validation windows chose
    results/tables/table_ch04_chapter_strategies.csv        Table 4.3: test MASE of Chronos-Bolt (small) under each
                                                            strategy on D1, D3, B1 and B2, with its trained weights

and prints both. Every score is a mean test MASE of results/tables/scores_per_forecast.csv, averaged as in the
notebooks (first over the windows of each series and horizon, then over the cells), and every deployed run is the
one the protocol of Notebook 12 picks: the lowest validation score among the model's runs on that dataset.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ch04_finetune.bridge import connect  # noqa: E402

DATASETS = ["D1", "D2", "D3", "D4", "B1", "B2"]
MODELS = {"chronos-bolt": "Chronos-Bolt (small)", "chronos2": "Chronos-2", "timesfm25": "TimesFM-2.5",
          "ttm": "TTM-r2", "moment": "MOMENT-1 (small)", "moirai11": "Moirai-1.1 (small)", "toto1": "Toto-1.0",
          "lag-llama": "Lag-Llama"}
# on D2 and D4, these three models read the covariates through their own runs (Notebooks 02, 11b and 11c);
# the other five read none, so their D2 and D4 scores are their D1 and D3 scores
COVARIATE_RUNS = {"chronos2": "chronos2", "ttm": "ttm_exog", "moirai11": "moirai11_cov"}
STRATEGY_NAMES = {"zero_shot": "zero-shot", "context_adapted": "context", "head": "head", "bitfit": "BitFit",
                  "lora": "LoRA", "dora": "DoRA", "full": "full", "new_layers": "new layers", "lpft": "LP-FT",
                  "last2": "last two blocks", "linear_probe": "head"}
# Table 4.3: (family, strategy key, name in the book)
BOLT_ROWS = [
    ("", "zero_shot", "Zero-shot"),
    ("Family 1: adapting without training", "bias_corrected", "Bias correction"),
    ("Family 1: adapting without training", "context_adapted", "Context length chosen on validation"),
    ("Family 2: training the head", "head", "Head only"),
    ("Family 2: training the head", "lpft", "LP-FT (head, then every weight)"),
    ("Family 2: training the head", "last2", "Head and the last two decoder blocks"),
    ("Family 3: parameter-efficient fine-tuning", "bitfit", "BitFit"),
    ("Family 3: parameter-efficient fine-tuning", "lora", "LoRA"),
    ("Family 3: parameter-efficient fine-tuning", "dora", "DoRA"),
    ("Family 4: full fine-tuning and its anchors", "full", "Full fine-tuning"),
    ("Family 4: full fine-tuning and its anchors", "full_l2sp", "Full with L2-SP"),
    ("Family 4: full fine-tuning and its anchors", "full_replay", "Full with replay"),
]


def mean_mase() -> pd.Series:
    """Mean test MASE per (dataset, run label), as the notebooks report it."""
    from ch04_finetune.report import summary

    scores = pd.read_csv(ROOT / "results" / "tables" / "scores_per_forecast.csv")
    return summary(scores, metrics=("MASE",), by=("dataset", "model")).set_index(["dataset", "model"])["MASE"]


def models_datasets(mase: pd.Series) -> pd.DataFrame:
    """Table 4.2: each model zero-shot and as deployed, on each dataset."""
    from ch04_finetune.report import load_runs
    from ch04_finetune.study import deployed

    runs = load_runs(ROOT, DATASETS)
    rows = []
    for key, name in MODELS.items():
        row = {"model": name}
        for d in DATASETS:
            if d in ("D2", "D4") and key in COVARIATE_RUNS:
                data, run_key = d, COVARIATE_RUNS[key]
            else:
                data, run_key = {"D2": "D1", "D4": "D3"}.get(d, d), key
            label = deployed(runs, data, run_key)
            row[f"{d} zero-shot"] = mase.get((data, f"{run_key}__zero_shot"), np.nan)
            row[f"{d} deployed"] = mase.get((data, label), np.nan) if label else np.nan
            strategy = label.split("__", 1)[1] if label else ""
            row[f"{d} strategy"] = STRATEGY_NAMES.get(strategy, strategy)
        rows.append(row)
    return pd.DataFrame(rows)


def bolt_strategies(mase: pd.Series) -> pd.DataFrame:
    """Table 4.3: Chronos-Bolt (small) under each strategy, with the number of weights it trains."""
    rows = []
    for family, key, name in BOLT_ROWS:
        record = json.loads((ROOT / "results" / "runs" / "D1" / f"chronos-bolt__{key}.json").read_text())
        row = {"family": family, "strategy": name,
               "trained weights": int((record.get("parameters") or {}).get("trainable") or 0)}
        for d in ["D1", "D3", "B1", "B2"]:
            row[d] = mase.get((d, f"chronos-bolt__{key}"), np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    connect(ROOT)  # finds Chapter 3, checks its data and puts its code on the path
    mase = mean_mase()
    out = ROOT / "results" / "tables"
    tables = {"table_ch04_chapter_models_datasets.csv": models_datasets(mase),
              "table_ch04_chapter_strategies.csv": bolt_strategies(mase)}
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    for name, table in tables.items():
        table = table.round(3)
        table.to_csv(out / name, index=False)
        print(f"\n{name}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
