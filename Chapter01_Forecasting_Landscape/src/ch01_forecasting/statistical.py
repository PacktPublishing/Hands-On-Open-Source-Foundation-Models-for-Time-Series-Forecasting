"""The statistical models of Notebook 02, fitted with statsforecast on one context window at a time.

Every model is refitted at every forecast origin on the same context (the last ``CONTEXT`` hours) and returns a point
forecast and the nine quantiles of the WQL, read from its symmetric prediction intervals at the levels 20, 40, 60 and
80 percent.
"""
from __future__ import annotations

import time

import numpy as np

# Twelve weeks of hours: long enough for 12 weekly cycles, short enough that TBATS and AutoTheta stay fast
CONTEXT = 2016
LEVELS = (20, 40, 60, 80)


def make_models(season: int = 24, week: int = 168) -> dict:
    """Fresh, unfitted model objects, in the order the notebook shows them."""
    from statsforecast.models import (AutoARIMA, AutoETS, AutoTBATS, AutoTheta, MSTL, Naive, SeasonalNaive)
    return {
        "Naive": Naive(),
        "Seasonal naive": SeasonalNaive(season_length=season),
        "AutoETS": AutoETS(season_length=season),
        "Holt-Winters damped": AutoETS(season_length=season, model="AAA", damped=True),
        "AutoTheta": AutoTheta(season_length=season),
        "MSTL + ETS": MSTL(season_length=[season, week], trend_forecaster=AutoETS(model="ZZN")),
        "TBATS": AutoTBATS(season_length=[season, week]),
        # the bounded search of the Forecasting Zoo (Notebook 01), here on the same context as the other models
        "AutoARIMA": AutoARIMA(season_length=season, max_p=3, max_q=3, max_P=1, max_Q=1, max_order=5,
                               stepwise=True, approximation=True),
    }


def quantiles_from_intervals(pred: dict, levels=LEVELS) -> np.ndarray:
    """The nine quantiles 0.1, ..., 0.9 (9, H) from central intervals at ``levels`` and the point forecast.

    A central interval at level L has its bounds at the quantiles 0.5 - L/200 and 0.5 + L/200, so the levels 80, 60,
    40 and 20 give the quantiles 0.1 to 0.4 and 0.6 to 0.9. The models here have symmetric intervals, so the median is
    the point forecast.
    """
    lower = [pred[f"lo-{level}"] for level in sorted(levels, reverse=True)]
    upper = [pred[f"hi-{level}"] for level in sorted(levels)]
    q = np.vstack([*lower, pred["mean"], *upper])
    return np.sort(q, axis=0)   # guards against crossing when an interval collapses to the point


def describe(name: str, fitted) -> str:
    """The specification each automatic model chose."""
    from statsforecast.arima import arima_string
    model = getattr(fitted, "model_", None)
    if name == "AutoARIMA":
        return arima_string(model).strip()
    if name in ("AutoETS", "Holt-Winters damped"):
        return model["method"]
    if name == "AutoTheta":
        kind = {"STM": "standard", "OTM": "optimised", "DSTM": "dynamic standard", "DOTM": "dynamic optimised"}
        seasonal = f", {model['decomposition_type']} seasonal adjustment" if model["decompose"] else ""
        return f"{kind.get(model['modeltype'], model['modeltype'])} theta{seasonal}"
    if name == "MSTL + ETS":
        return f"MSTL (24, 168) with {fitted.trend_forecaster.model_['method']} on the adjusted series"
    if name == "TBATS":
        d = model["description"]
        parts = [f"harmonics {tuple(int(k) for k in model['k_vector'])}",
                 "Box-Cox" if d["use_boxcox"] else "no Box-Cox",
                 ("damped trend" if d["use_damped_trend"] else "trend") if d["use_trend"] else "no trend",
                 f"ARMA({model['p']},{model['q']}) errors" if d["use_arma_errors"] else "white-noise errors"]
        return ", ".join(parts)
    return {"Naive": "last value", "Seasonal naive": "value 24 hours earlier"}.get(name, "")


def fit_forecast(name: str, model, context, horizon: int, levels=LEVELS) -> dict:
    """Fit ``model`` on ``context`` and forecast ``horizon`` steps: point, quantiles, fitted values and seconds."""
    start = time.perf_counter()
    fitted = model.fit(np.asarray(context, float))
    pred = fitted.predict(h=horizon, level=list(levels))
    seconds = time.perf_counter() - start
    try:
        in_sample = np.asarray(fitted.predict_in_sample()["fitted"], float)
    except Exception:   # a model without in-sample fitted values
        in_sample = np.full(len(context), np.nan)
    return {"point": np.asarray(pred["mean"], float), "quantiles": quantiles_from_intervals(pred, levels),
            "fitted": in_sample, "seconds": seconds, "spec": describe(name, fitted), "model": fitted}
