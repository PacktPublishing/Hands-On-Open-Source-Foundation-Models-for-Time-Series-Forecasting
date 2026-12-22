"""The gradient-boosting forecasters of Notebook 03: LightGBM on lag and calendar features with mlforecast.

Every variant is refitted at every forecast origin on all the hours before it. Features at time t use only values up
to t - 1 (mlforecast shifts before it computes rolling means), the conformal calibration windows lie inside the
history, and the only inputs used for the future are calendar features, which are known in advance.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .statistical import LEVELS, quantiles_from_intervals

LAGS = (1, 2, 3, 24, 48, 168)
LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, random_state=0, verbosity=-1, n_jobs=4)
CALIBRATION_WINDOWS = 10


def long_frame(frames: dict) -> pd.DataFrame:
    """The oil temperature of each transformer as one long table (``unique_id``, ``ds``, ``y``)."""
    return pd.concat([pd.DataFrame({"unique_id": name, "ds": frame["date"], "y": frame["OT"].astype(float)})
                      for name, frame in frames.items()], ignore_index=True)


def make_forecaster(target_transform: str | None = None):
    """mlforecast with one LightGBM model, six lags, two rolling means and two calendar features."""
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from mlforecast.target_transforms import Differences, LocalStandardScaler

    transforms = {None: None, "standardised": [LocalStandardScaler()], "differenced": [Differences([1])]}
    return MLForecast(models={"LightGBM": lgb.LGBMRegressor(**LGBM_PARAMS)}, freq="h", lags=list(LAGS),
                      lag_transforms={1: [RollingMean(window_size=24)], 24: [RollingMean(window_size=168)]},
                      date_features=["hour", "dayofweek"], target_transforms=transforms[target_transform])


def fit_forecast(long: pd.DataFrame, series, origin: int, horizon: int, *, target_transform=None, direct=False,
                 intervals=True) -> dict:
    """Fit on the ``origin`` hours before the origin of each series in ``series`` and forecast ``horizon`` hours.

    Returns, per series, the point forecast and the nine quantiles (NaN without intervals), plus the seconds taken and
    the fitted forecaster.
    """
    from mlforecast.utils import PredictionIntervals

    history = pd.concat([long.loc[long.unique_id == s].iloc[:origin] for s in series], ignore_index=True)
    fc = make_forecaster(target_transform)
    start = time.perf_counter()
    fc.fit(history, static_features=[], max_horizon=horizon if direct else None,
           prediction_intervals=PredictionIntervals(n_windows=CALIBRATION_WINDOWS, h=horizon) if intervals else None)
    pred = fc.predict(h=horizon, level=list(LEVELS) if intervals else None)
    seconds = time.perf_counter() - start
    out = {"seconds": seconds, "forecaster": fc}
    for s in series:
        p = pred[pred.unique_id == s]
        point = p["LightGBM"].to_numpy(float)
        if intervals:
            bounds = {f"{k}-{lv}": p[f"LightGBM-{k}-{lv}"].to_numpy(float) for k in ("lo", "hi") for lv in LEVELS}
            quantiles = quantiles_from_intervals({"mean": point, **bounds})
        else:
            quantiles = np.full((9, horizon), np.nan)
        out[s] = {"point": point, "quantiles": quantiles}
    return out


def importance(forecaster) -> pd.Series:
    """Share of the total split gain of each feature in the fitted (recursive) LightGBM model."""
    model = forecaster.models_["LightGBM"]
    gain = model.booster_.feature_importance(importance_type="gain")
    s = pd.Series(gain, index=model.booster_.feature_name())
    return (s / s.sum()).sort_values(ascending=False)
