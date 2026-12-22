"""The measurements of Notebook 00: seasonality, the strength of trend and season, stationarity tests and
cross-correlations. Each function takes plain arrays so it can be reused on any series."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.stattools import acf, adfuller, kpss


def autocorrelation(y, max_lag: int) -> np.ndarray:
    """Sample autocorrelations r_0 ... r_max_lag."""
    return acf(np.asarray(y, float), nlags=max_lag, fft=True)


def strength(trend, seasonal, resid) -> tuple[float, float]:
    """Strength of trend and of one seasonal component: 1 - Var(R) / Var(component + R), floored at 0."""
    r = np.var(resid)
    return max(0.0, 1 - r / np.var(trend + resid)), max(0.0, 1 - r / np.var(seasonal + resid))


def mstl_parts(y: pd.Series, periods=(24, 168)) -> pd.DataFrame:
    """MSTL decomposition: columns trend, one seasonal column per period, and the remainder."""
    res = MSTL(y, periods=list(periods)).fit()
    parts = pd.DataFrame({"trend": res.trend}, index=y.index)
    seasonal = res.seasonal if res.seasonal.ndim > 1 else res.seasonal.to_frame()
    for p, col in zip(periods, seasonal.columns):
        parts[f"season {p}"] = seasonal[col].to_numpy()
    parts["remainder"] = res.resid.to_numpy()
    return parts


def mstl_strengths(parts: pd.DataFrame) -> dict:
    """Strength of the trend and of every seasonal column of ``mstl_parts``."""
    out = {"trend": strength(parts["trend"], 0, parts["remainder"])[0]}
    for col in parts.columns:
        if col.startswith("season"):
            out[col] = strength(0, parts[col], parts["remainder"])[1]
    return out


def seasonal_strength(y, period: int) -> float:
    """Strength of the seasonal component of a robust STL decomposition with one period."""
    res = STL(np.asarray(y, float), period=period, robust=True).fit()
    return strength(res.trend, res.seasonal, res.resid)[1]


def stationarity_tests(y) -> dict:
    """ADF (null: a unit root) and KPSS (null: stationary around a constant) on one series. KPSS p-values come from
    a table that stops at 0.01 and 0.10, so they are reported as bounds there."""
    y = np.asarray(y, float)
    adf = adfuller(y, regression="c", autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = kpss(y, regression="c", nlags="auto")
    kp = f"{k[1]:.3f}"
    if k[1] <= 0.01:
        kp = "< 0.01"
    elif k[1] >= 0.1:
        kp = "> 0.10"
    return {"ADF statistic": adf[0], "ADF p-value": adf[1], "ADF lags": adf[2], "KPSS statistic": k[0],
            "KPSS p-value": kp, "KPSS lags": k[2],
            "verdict": verdict(adf[1] < 0.05, k[1] < 0.05)}


def verdict(adf_rejects: bool, kpss_rejects: bool) -> str:
    if adf_rejects and not kpss_rejects:
        return "stationary (both tests agree)"
    if not adf_rejects and kpss_rejects:
        return "unit root (both tests agree)"
    if adf_rejects and kpss_rejects:
        return "tests disagree: slow drift or a near unit root"
    return "neither test rejects: too little evidence"


def lagged_correlation(target, driver, lags=(0, 1, 24, 168)) -> dict:
    """Correlation between the target at time t and the driver at time t - lag."""
    target, driver = np.asarray(target, float), np.asarray(driver, float)
    return {lag: float(np.corrcoef(target[lag:], driver[:len(driver) - lag])[0, 1]) for lag in lags}
