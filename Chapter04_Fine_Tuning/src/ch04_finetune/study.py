# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Tables of the study notebooks (09 to 13): data budget, hyperparameters, forgetting, ensembles and the final
comparison. Every function reads stored runs and forecasts; nothing here trains."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .probabilistic import QCOLS as QCOLS_ALL
from .report import summary

PER_YEAR = {"D1": 365.25, "D2": 365.25, "D3": 12, "D4": 12, "B1": 252, "B2": 252}
CH3_FOUNDATION_TOP = {"D1": "chronos-bolt", "D3": "chronos-bolt", "B1": "timesfm25", "B2": "ttm"}


def training_rows(run: dict) -> int | None:
    """Number of training rows a run read, from its protocol summary ('... (4,500)')."""
    m = re.search(r"\(([\d,]+)\)", str(run.get("protocol", {}).get("training rows", "")))
    return int(m.group(1).replace(",", "")) if m else None


def validation_score(run: dict | None) -> float | None:
    if not run:
        return None
    return (run.get("validation_wql") or {}).get("fine_tuned")


def budget_table(scores: pd.DataFrame, runs: dict, dataset: str, rows: list[tuple[str, str]], names=None,
                 metrics=("MASE", "RMSE", "WQL", "coverage_80")) -> pd.DataFrame:
    """One row per (strategy, run label): years of training data, validation score, kept weights and test metrics.

    rows: [(strategy name for the table, label)], e.g. [("full", "chronos-bolt__full_last1y"), ...].
    """
    names = names or {}
    s = summary(scores[scores["dataset"] == dataset], metrics=metrics, by=("model",)).set_index("model")
    out = []
    for strat, lab in rows:
        r = runs.get((dataset, lab))
        if r is None or lab not in s.index:
            continue
        n = training_rows(r)
        out.append({"strategy": strat, "run": names.get(lab, lab),
                    "years of training data": None if n is None else n / PER_YEAR[dataset],
                    "validation score": validation_score(r),
                    "fine-tuned weights kept": not str(r.get("kept", "")).startswith("zero-shot"),
                    **{m: s.loc[lab, m] for m in metrics if m in s.columns}})
    t = pd.DataFrame(out)
    for c in ["years of training data", "validation score"]:
        if c in t:
            t[c] = pd.to_numeric(t[c])
    return t


def grid_table(scores: pd.DataFrame, runs: dict, dataset: str, rows: list[tuple[str, str, str]], names=None,
               metrics=("MASE", "RMSE")) -> pd.DataFrame:
    """Hyperparameter grid: one row per (strategy, setting, label) with the validation score, the step the protocol
    kept and the test metrics; the setting with the lowest validation score per strategy is marked."""
    s = summary(scores[scores["dataset"] == dataset], metrics=metrics, by=("model",)).set_index("model")
    out = []
    for strat, setting, lab in rows:
        r = runs.get((dataset, lab))
        if r is None:
            continue
        t = r.get("train", {})
        out.append({"strategy": strat, "setting": setting, "validation score": validation_score(r),
                    "chosen step": t.get("best_step"), "steps run": t.get("steps_run"),
                    **{m: s.loc[lab, m] if lab in s.index else np.nan for m in metrics}})
    t = pd.DataFrame(out)
    if len(t):
        t["validation score"] = pd.to_numeric(t["validation score"])     # a run without one: NaN, never chosen
        best = t.groupby("strategy")["validation score"].transform("min")
        t["chosen on validation"] = np.isclose(t["validation score"], best)
    return t


def forgetting_table(cross: pd.DataFrame, ch3: pd.DataFrame, rows: list[tuple[str, str, str]], reference: str,
                     metric="MASE") -> pd.DataFrame:
    """Out-of-domain scores of models fine-tuned elsewhere, relative to the zero-shot model on the same windows.

    cross: scores of results/forecasts_cross (labels '<name>_from_<dataset>'); ch3: Chapter 3's scores, holding the
    zero-shot ``reference`` on every dataset. rows: [(trained on, run name for the table, label prefix)].
    Returns one row per (trained on, run) and one column per scored dataset: the change of ``metric`` in percent
    (positive = worse than zero-shot: forgetting).
    """
    ref = summary(ch3[ch3["model"] == reference], metrics=(metric,), by=("dataset",)).set_index("dataset")[metric]
    got = summary(cross, metrics=(metric,), by=("dataset", "model")).set_index(["dataset", "model"])[metric]
    out = []
    for train, run_name, prefix in rows:
        lab = f"{prefix}_from_{train}"
        rec = {"trained on": train, "run": run_name}
        for d in ref.index:
            if (d, lab) in got.index:
                rec[d] = 100 * (got[(d, lab)] / ref[d] - 1)
        out.append(rec)
    return pd.DataFrame(out).set_index(["trained on", "run"])


def ensemble_forecasts(fc: pd.DataFrame, labels: list[str], name: str, weights: dict | None = None,
                       how: str = "mean") -> pd.DataFrame:
    """Combine stored forecasts of ``labels`` (same dataset and windows) into one run called ``name``.

    how="mean" averages the point forecasts and every quantile (weights optional, normalised to 1); how="median"
    takes the median of the point forecasts and of each quantile. Quantile columns are kept only when every member
    has them.
    """
    key = ["dataset", "series", "horizon", "window", "step", "ds"]
    parts = [fc[fc["model"] == l] for l in labels]
    if any(p.empty for p in parts):
        missing = [l for l, p in zip(labels, parts) if p.empty]
        raise ValueError(f"no stored forecasts for {missing}")
    qcols = [q for q in QCOLS_ALL if all(q in p.columns and p[q].notna().all() for p in parts)]
    cols = ["y_pred", *qcols]
    stack = pd.concat([p.set_index(key)[cols].add_suffix(f"@{i}") for i, p in enumerate(parts)], axis=1, join="inner")
    first = parts[0].set_index(key)
    out = first.loc[stack.index, [c for c in first.columns if c not in QCOLS_ALL and c not in ("y_pred", "model")]].copy()
    w = np.array([1.0 if weights is None else float(weights[l]) for l in labels])
    w = w / w.sum()
    for c in cols:
        m = stack[[f"{c}@{i}" for i in range(len(parts))]].to_numpy(float)
        out[c] = (m * w).sum(axis=1) if how == "mean" else np.median(m, axis=1)
    if qcols:                                     # keep the quantiles ordered after combining
        out[qcols] = np.sort(out[qcols].to_numpy(float), axis=1)
    out["model"] = name
    return out.reset_index()


# regular expressions: the data-budget tags (_last1y, _last5y, ...) must not catch the strategy "last2"
STUDY_TAGS = (r"_last\d+y", "_lr", "_r2", "_r4", "_r16", "_r32", "_wise_a", "__global", "_replay")


def deployable(runs: dict, dataset: str, key: str) -> list[str]:
    """Stored runs of model ``key`` on ``dataset`` that a practitioner could deploy: every strategy and adaptation,
    but not the study runs (data budgets, other learning rates and ranks) nor the robustness runs of Notebook 10."""
    study = re.compile("|".join(STUDY_TAGS))
    return [l for (d, l) in runs if d == dataset and l.startswith(key + "__") and not study.search(l)]


def deployed(runs: dict, dataset: str, key: str, labels=None) -> str | None:
    """The run of model ``key`` the protocol deploys on ``dataset``: the lowest validation score among its
    deployable runs (zero-shot included; runs without a validation score, such as the bias correction whose
    shift is estimated on the validation windows themselves, cannot be chosen)."""
    labels = deployable(runs, dataset, key) if labels is None else labels
    best, lab = np.inf, None
    # the zero-shot run first: a run that ties with it (one that kept the zero-shot weights) is not deployed
    for (d, l), r in sorted(runs.items(), key=lambda kv: not kv[0][1].endswith("__zero_shot")):
        if d != dataset or l not in labels:
            continue
        v = validation_score(r)
        if v is not None and np.isfinite(v) and v < best:
            best, lab = v, l
    return lab


def write_forecasts(df: pd.DataFrame, root4, dataset: str, name: str, sub="forecasts"):
    out = Path(root4) / "results" / sub / dataset / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
