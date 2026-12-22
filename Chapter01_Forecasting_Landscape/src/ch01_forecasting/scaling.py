"""Notebook 07: what it costs to forecast 10, 30, 100, 300 and all 767 series of the Hospital dataset with local,
global and zero-shot models.

Local models (AutoETS, AutoARIMA) fit one model per series. The global models (LightGBM on lag features, N-HiTS) fit
one model to all series of a subset. Chronos-Bolt-Small fits nothing. Every method sees the same history (all values
before the last ``horizon`` ones) and is scored on the held-out values, as in Notebook 06. The subsets are nested: the
first 10 series of a fixed random order are in every larger subset, so the same 10 series can be scored at each size.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .benchmarks import run_bolt, statistical_models
from .scores import TAUS

SIZES = (10, 30, 100, 300, None)       # None = every series
SEED = 0
NHITS_STEPS = 300


def order(history: pd.DataFrame) -> np.ndarray:
    """The series identifiers in a fixed random order; a subset of size n is the first n of them."""
    ids = history["unique_id"].drop_duplicates().astype(str).to_numpy()
    return np.random.default_rng(SEED).permutation(ids)


def subset(history: pd.DataFrame, test: pd.DataFrame, ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    keep = set(ids)
    return (history[history["unique_id"].astype(str).isin(keep)].reset_index(drop=True),
            test[test["unique_id"].astype(str).isin(keep)].reset_index(drop=True))


def _split(pred: pd.DataFrame, cols: list[str], point_col: str | None) -> dict:
    out = {}
    for sid, p in pred.groupby("unique_id", sort=False):
        raw = np.vstack([p[c].to_numpy(float) for c in cols]) if cols else None
        point = p[point_col].to_numpy(float) if point_col else raw[len(cols) // 2]
        q = np.sort(raw, axis=0) if raw is not None else np.full((len(TAUS), len(point)), np.nan)
        out[str(sid)] = (point, q)
    return out


def run_local(history: pd.DataFrame, info, name: str) -> tuple[dict, float]:
    """One statsforecast model fitted to every series separately, on all CPU cores."""
    from statsforecast import StatsForecast
    model = statistical_models(info.season)[name]
    start = time.perf_counter()
    pred = StatsForecast(models=[model], freq=info.freq, n_jobs=-1).forecast(df=history, h=info.horizon,
                                                                            level=[20, 40, 60, 80])
    seconds = time.perf_counter() - start
    col = [c for c in pred.columns if c not in ("unique_id", "ds") and "-lo-" not in c and "-hi-" not in c][0]
    cols = ([f"{col}-lo-{lv}" for lv in (80, 60, 40, 20)] + [col] + [f"{col}-hi-{lv}" for lv in (20, 40, 60, 80)])
    return _split(pred, cols, col), seconds


def make_lightgbm(info):
    """One LightGBM for all series; each series is standardised by its own mean and standard deviation first, so that
    series of very different sizes can share one model. Point forecasts only, made recursively."""
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from mlforecast.target_transforms import LocalStandardScaler
    hourly = info.freq == "h"
    return MLForecast(models={"LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                                            min_child_samples=10, random_state=SEED, verbosity=-1,
                                                            n_jobs=4)},
                      freq=info.freq, lags=[1, 2, 3, 24, 48, 168] if hourly else [1, 2, 3, 6, 12],
                      lag_transforms={1: [RollingMean(window_size=24 if hourly else 12)]},
                      date_features=["hour", "dayofweek"] if hourly else ["month"],
                      target_transforms=[LocalStandardScaler()])


def run_lightgbm(history: pd.DataFrame, info) -> tuple[dict, float]:
    fc = make_lightgbm(info)
    start = time.perf_counter()
    fc.fit(history, static_features=[])
    pred = fc.predict(h=info.horizon)
    seconds = time.perf_counter() - start
    return _split(pred, [], "LightGBM"), seconds


def make_nhits(info, max_steps: int = NHITS_STEPS):
    """One N-HiTS for all series, trained with the quantile loss on the nine levels. Each input window is standardised
    by its own mean and standard deviation (scaler_type="standard")."""
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import NHITS
    return NHITS(h=info.horizon, input_size=168 if info.freq == "h" else 2 * info.horizon,
                 loss=MQLoss(quantiles=list(TAUS)), max_steps=max_steps, learning_rate=1e-3, scaler_type="standard",
                 batch_size=32, windows_batch_size=128, start_padding_enabled=True, random_seed=SEED,
                 accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                 enable_model_summary=False, alias="NHITS")


def run_nhits(history: pd.DataFrame, info) -> tuple[dict, float]:
    import torch
    from neuralforecast import NeuralForecast
    torch.set_num_threads(4)
    nf = NeuralForecast(models=[make_nhits(info)], freq=info.freq)
    start = time.perf_counter()
    nf.fit(df=history, val_size=0)
    pred = nf.predict()
    seconds = time.perf_counter() - start
    cols = [c for c in pred.columns if c.startswith("NHITS")]
    cols = sorted(cols, key=lambda c: (0 if "lo" in c else 2 if "hi" in c else 1,
                                       -float(c.split("-")[-1]) if "lo" in c else float(c.split("-")[-1])
                                       if "hi" in c else 0))
    return _split(pred, cols, None), seconds


METHODS = {
    "AutoETS": ("local", lambda h, info: run_local(h, info, "AutoETS")),
    "AutoARIMA": ("local", lambda h, info: run_local(h, info, "AutoARIMA")),
    "LightGBM": ("global", run_lightgbm),
    "N-HiTS": ("global", run_nhits),
    "Chronos-Bolt-Small": ("zero-shot", run_bolt),
}


def fitted_models(kind: str, n: int) -> int:
    """How many models are estimated to forecast n series."""
    return {"local": n, "global": 1, "zero-shot": 0}[kind]


def loglog_slope(n, seconds) -> float:
    """Least-squares slope of log(seconds) on log(n): 1 means the time grows in proportion to the number of series."""
    return float(np.polyfit(np.log(np.asarray(n, float)), np.log(np.asarray(seconds, float)), 1)[0])
