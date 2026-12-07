# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Comparisons with Chapter 3: the zero-shot reproduction check, gains over zero-shot, and paired tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["series", "horizon", "window", "step"]


def load_ch3(root3, dataset, model) -> pd.DataFrame:
    """Chapter 3's stored forecasts of one model on one dataset."""
    return pd.read_csv(Path(root3) / "results" / "forecasts" / dataset / f"{model}.csv", parse_dates=["ds"])


def load_ch4(root4, dataset, label, smoke=False) -> pd.DataFrame:
    sub = "forecasts_smoke" if smoke else "forecasts"
    return pd.read_csv(Path(root4) / "results" / sub / dataset / f"{label}.csv", parse_dates=["ds"])


def reproduction_check(ours: pd.DataFrame, ch3: pd.DataFrame) -> dict:
    """How far our zero-shot rerun is from Chapter 3's stored forecasts on the rows both have."""
    m = ours.merge(ch3[KEYS + ["y_pred", "y_true"]], on=KEYS, suffixes=("", "_ch3"))
    if m.empty:
        return {"rows": 0}
    gap = (m["y_pred"] - m["y_pred_ch3"]).abs()
    rel = gap / m["y_pred_ch3"].abs().clip(lower=1e-9)
    return {"rows": int(len(m)), "max_abs_gap": float(gap.max()), "max_rel_gap_percent": float(100 * rel.max()),
            "mean_abs_gap": float(gap.mean()),
            "same_truth": bool(np.allclose(m["y_true"], m["y_true_ch3"]))}


def gains(agg: pd.DataFrame, reference: str, metrics=("MASE", "RMSSE"), by=("dataset", "series", "horizon")):
    """Percentage change of each metric against ``reference`` (negative = better), per cell of ``by``."""
    by = list(by)
    ref = agg[agg["model"] == reference].set_index(by)[list(metrics)]
    out = []
    for m, g in agg[agg["model"] != reference].groupby("model"):
        g = g.set_index(by)[list(metrics)]
        common = g.index.intersection(ref.index)
        d = 100 * (g.loc[common] / ref.loc[common] - 1)
        d.columns = [f"{c} change %" for c in d.columns]
        out.append(d.assign(model=m).reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def dm_test(e1, e2, h=1, power=1, kernel="rectangular"):
    """Diebold-Mariano test of equal accuracy with the Harvey-Leybourne-Newbold small-sample correction.

    e1, e2: forecast errors of the two models on the same targets (time order); loss |e|^power; h: forecast
    horizon (the variance keeps the autocovariances up to lag h - 1). kernel "rectangular" is the original test;
    "bartlett" weights lag k by 1 - k/h (Newey-West), which keeps the variance positive when h is large. Returns
    (statistic, two-sided p-value from Student's t with n - 1 degrees of freedom); a negative statistic means
    model 1 has the smaller loss.
    """
    from scipy import stats

    d = np.abs(np.asarray(e1, float)) ** power - np.abs(np.asarray(e2, float)) ** power
    n = len(d)
    h = max(1, min(int(h), n - 1))
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    w = [1.0] + [(1 - k / h) if kernel == "bartlett" else 1.0 for k in range(1, h)]
    var = (gam[0] + 2 * sum(wk * g for wk, g in zip(w[1:], gam[1:]))) / n
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    hln = np.sqrt(max(n + 1 - 2 * h + h * (h - 1) / n, 0) / n)
    stat = hln * dm
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)
