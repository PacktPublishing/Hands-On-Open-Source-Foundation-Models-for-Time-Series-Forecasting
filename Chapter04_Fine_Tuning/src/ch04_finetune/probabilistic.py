# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""A light probabilistic check: did fine-tuning keep the forecast intervals honest?

Fine-tuning on a short history can shrink the forecast distribution until the intervals no longer cover the truth
(reported for energy series after fine-tuning, Obermeier et al., 2026). Three numbers per forecast catch that:

* weighted quantile loss over the nine quantiles (an approximation of the CRPS; Gneiting and Raftery, 2007):
  WQL = 2 * sum_t sum_q rho_q(y_t - q_t) / (Q * sum_t |y_t|);
* coverage of the 10% to 90% interval (nominal 80%);
* the scaled interval (Winkler) score of that interval, MSIS, divided by the in-sample naive MAE as MASE is, so
  datasets can be compared (the M4 competition's interval measure).

Chapter 5 treats probabilistic evaluation properly; this module only flags a collapse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TAUS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
QCOLS = [f"q{int(round(100 * t))}" for t in TAUS]


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def interval_metrics(y, lo, hi, alpha=0.2, scale=1.0):
    """Coverage and the scaled interval score of a central (1 - alpha) interval."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    width = hi - lo
    penalty = (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return {"coverage_80": float(np.mean((y >= lo) & (y <= hi))), "MSIS": float(np.mean(width + penalty) / scale),
            "width_80": float(np.mean(width))}


def score_quantiles(forecasts: pd.DataFrame, histories: dict, lag_of) -> pd.DataFrame:
    """One row per (dataset, model, series, horizon, window) with WQL, coverage_80, MSIS and width_80.

    histories: {(dataset, series, horizon, window): in-sample values} for the MSIS scale (in-sample MAE of the
    naive rule with lag ``lag_of(dataset)``, as for MASE). Rows without quantiles are skipped.
    """
    rows = []
    have = [c for c in QCOLS if c in forecasts.columns]
    if len(have) != len(QCOLS):
        return pd.DataFrame()
    f = forecasts.dropna(subset=QCOLS)
    for (ds, m, s, h, w), g in f.groupby(["dataset", "model", "series", "horizon", "window"], sort=False):
        g = g.sort_values("step")
        y = g["y_true"].to_numpy(float)
        Q = g[QCOLS].to_numpy(float).T
        wql = 2 * sum(pinball(y, Q[k], t).sum() for k, t in enumerate(TAUS)) / (len(TAUS) * np.abs(y).sum())
        hist = histories[(ds, s, int(h), int(w))]
        lag = lag_of(ds)
        scale = float(np.mean(np.abs(hist[lag:] - hist[:-lag])))
        rows.append({"dataset": ds, "model": m, "series": s, "horizon": int(h), "window": int(w), "WQL": wql,
                     **interval_metrics(y, Q[0], Q[-1], 0.2, scale)})
    return pd.DataFrame(rows)
