"""Scores for point and probabilistic forecasts, defined as in Chapters 3 and 4 of the book.

The functions take one forecast at a time: ``y`` holds the H actual values, ``history`` the values up to the forecast
origin, and a probabilistic forecast comes as samples (M, H) or as quantiles (K, H) at the levels ``taus``. The
original Forecasting Zoo scorer (``metrics.py``) is left as it was; these functions add the scaled and quantile scores.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

# The nine quantile levels of the weighted quantile loss (WQL), as in Chapter 4 and GIFT-Eval
TAUS = np.round(np.arange(0.1, 1.0, 0.1), 1)


def seasonal_naive(history, horizon: int, season: int):
    """Repeat the last ``season`` values of ``history`` until ``horizon`` steps are filled (season 1: the naive rule)."""
    history = np.asarray(history, float)
    return history[len(history) - season + np.arange(horizon) % season]


def naive_scale(history, lag: int, power: int = 1) -> float:
    """Mean absolute (power 1) or squared (power 2) in-sample error of the seasonal naive rule with lag ``lag``."""
    history = np.asarray(history, float)
    d = np.abs(history[lag:] - history[:-lag]) ** power
    return float(d.mean())


def mase(y, point, history, lag: int) -> float:
    """Mean absolute scaled error: MAE divided by the in-sample MAE of the seasonal naive rule (Chapter 3)."""
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(point, float))) / naive_scale(history, lag))


def rmsse(y, point, history, lag: int) -> float:
    """Root mean squared scaled error: the square root of MSE over the in-sample MSE of the seasonal naive rule."""
    mse = np.mean((np.asarray(y, float) - np.asarray(point, float)) ** 2)
    return float(np.sqrt(mse / naive_scale(history, lag, power=2)))


def pinball(y, q, tau):
    """The pinball (quantile) loss of the quantile forecast ``q`` at level ``tau``."""
    d = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(tau * d, (tau - 1) * d)


def quantiles_from_samples(samples, taus=TAUS):
    """Empirical quantiles (K, H) of samples (M, H)."""
    return np.quantile(np.asarray(samples, float), taus, axis=0)


def quantiles_from_normal(loc, scale, taus=TAUS):
    """Quantiles (K, H) of independent Normal forecasts."""
    loc, scale = np.asarray(loc, float), np.asarray(scale, float)
    return loc[None, :] + norm.ppf(np.asarray(taus))[:, None] * scale[None, :]


def wql(y, quantiles, taus=TAUS) -> float:
    """Weighted quantile loss (as in Chapter 4): twice the mean pinball loss over the K levels, summed over the
    horizon and divided by the sum of absolute actual values. With K = 9 the factor is 2/9."""
    y = np.asarray(y, float)
    q = np.asarray(quantiles, float)
    taus = np.asarray(taus, float)
    loss = sum(pinball(y, q[k], tau).sum() for k, tau in enumerate(taus))
    return float(2 * loss / (len(taus) * np.abs(y).sum()))


def crps_samples(y, samples, fair: bool = False):
    """CRPS of an ensemble for every target: E|X - y| - 0.5 E|X - X'| (``fair``: the pairs exclude i = j)."""
    y = np.asarray(y, float)
    x = np.sort(np.asarray(samples, float), axis=0)
    m = len(x)
    w = 2 * np.arange(1, m + 1) - m - 1          # sum over i, j of |x_i - x_j| = 2 sum_i w_i x_(i)
    spread = (w[:, None] * x).sum(axis=0) / (m * (m - 1) if fair else m * m)
    return np.abs(x - y).mean(axis=0) - spread


def crps_normal(y, loc, scale):
    """Closed-form CRPS of a Normal forecast N(loc, scale^2) for every target."""
    z = (np.asarray(y, float) - loc) / scale
    return scale * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_quantiles(y, quantiles, taus):
    """CRPS approximated from quantiles: twice the pinball loss averaged over evenly spaced levels."""
    q = np.asarray(quantiles, float)
    return 2 * np.mean([pinball(y, q[k], tau) for k, tau in enumerate(taus)], axis=0)


def interval(quantiles, taus, level: int):
    """Lower and upper bound of the central ``level`` % interval, read from quantiles at levels ``taus``."""
    taus = list(np.round(np.asarray(taus, float), 3))
    a = round((1 - level / 100) / 2, 3)
    return np.asarray(quantiles)[taus.index(a)], np.asarray(quantiles)[taus.index(round(1 - a, 3))]


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_score(y, lo, hi, level: int):
    """Interval (Winkler) score of a central interval: its width plus 2/alpha times every miss."""
    alpha = 1 - level / 100
    y = np.asarray(y, float)
    return (hi - lo) + (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))


def pit(y, samples):
    """Probability integral transform: the share of samples at or below each actual value (randomised for ties)."""
    x = np.asarray(samples, float)
    y = np.asarray(y, float)
    below = (x < y).mean(axis=0)
    equal = (x == y).mean(axis=0)
    return below + np.random.default_rng(0).uniform(size=y.shape) * equal


def score_quantile_forecast(y, quantiles, history, season: int, taus=TAUS, point=None) -> dict:
    """All scores of one quantile forecast: MAE, RMSE, MASE, RMSSE (of the median or ``point``), WQL, and the
    coverage and width of the 80% interval."""
    y = np.asarray(y, float)
    q = np.asarray(quantiles, float)
    taus = list(np.round(np.asarray(taus, float), 3))
    med = q[taus.index(0.5)] if point is None else np.asarray(point, float)
    lo, hi = interval(q, taus, 80)
    return {"MAE": float(np.mean(np.abs(y - med))), "RMSE": float(np.sqrt(np.mean((y - med) ** 2))),
            "MASE": mase(y, med, history, season), "RMSSE": rmsse(y, med, history, season),
            "WQL": wql(y, q, taus), "coverage_80": coverage(y, lo, hi), "width_80": float(np.mean(hi - lo))}


def smape(y, point) -> float:
    """Symmetric MAPE in percent: 200 times the mean of |y - point| / (|y| + |point|)."""
    y, point = np.asarray(y, float), np.asarray(point, float)
    return float(200 * np.mean(np.abs(y - point) / (np.abs(y) + np.abs(point))))


def quantile_rank(y, quantiles) -> np.ndarray:
    """For each target, how many of the K sorted quantiles lie below it (0 to K). For a calibrated forecast with
    the nine levels 0.1, ..., 0.9 each of the ten values is equally likely: a quantile version of the PIT."""
    q = np.sort(np.asarray(quantiles, float), axis=0)
    return (q < np.asarray(y, float)[None, :]).sum(axis=0)


def diebold_mariano(loss_a, loss_b, lag: int) -> tuple[float, float]:
    """Diebold-Mariano statistic and two-sided Normal p-value for equal mean loss, with a Newey-West (Bartlett)
    long-run variance up to ``lag``. Negative values favour ``a``."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    u = d - d.mean()
    lrv = u @ u / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    stat = d.mean() / np.sqrt(lrv / n)
    return float(stat), float(2 * norm.sf(abs(stat)))
