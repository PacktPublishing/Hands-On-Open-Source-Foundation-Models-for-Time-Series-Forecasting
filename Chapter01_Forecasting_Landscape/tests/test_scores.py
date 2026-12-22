"""Identities of the scores in scores.py, and the scaled and quantile scores of the Forecasting Zoo."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ch01_forecasting import metrics, scores

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def test_wql_of_a_point_forecast_is_the_weighted_absolute_percentage_error():
    y, p = RNG.normal(10, 2, 50), RNG.normal(10, 2, 50)
    q = np.repeat(p[None, :], len(scores.TAUS), axis=0)
    assert scores.wql(y, q) == pytest.approx(np.abs(y - p).sum() / np.abs(y).sum(), rel=1e-12)


def test_crps_of_one_path_is_the_absolute_error():
    y, p = RNG.normal(size=20), RNG.normal(size=20)
    np.testing.assert_allclose(scores.crps_samples(y, p[None, :]), np.abs(y - p))


def test_crps_matches_the_original_zoo_scorer():
    y, x = RNG.normal(size=30), RNG.normal(size=(64, 30))
    np.testing.assert_allclose(scores.crps_samples(y, x), metrics.ensemble_crps(y, x), rtol=1e-12)


def test_three_routes_to_the_crps_of_a_normal_agree():
    y, loc, scale = np.array([0.3, -1.2, 2.5]), np.zeros(3), np.ones(3)
    exact = scores.crps_normal(y, loc, scale)
    taus = np.arange(1, 200) / 200
    from_quantiles = scores.crps_quantiles(y, scores.quantiles_from_normal(loc, scale, taus), taus)
    samples = np.random.default_rng(1).normal(size=(200_000, 3))
    np.testing.assert_allclose(from_quantiles, exact, rtol=0.01)
    np.testing.assert_allclose(scores.crps_samples(y, samples, fair=True), exact, rtol=0.01)


def test_mase_of_the_in_sample_seasonal_naive_rule_is_one():
    history = RNG.normal(size=500).cumsum()
    lag = 24
    assert scores.mase(history[lag:], history[:-lag], history, lag) == pytest.approx(1.0)
    assert scores.rmsse(history[lag:], history[:-lag], history, lag) == pytest.approx(1.0)


def test_interval_score_and_coverage():
    y, lo, hi = np.array([0.0, 2.0, 5.0]), np.ones(3), 3 * np.ones(3)
    assert scores.coverage(y, lo, hi) == pytest.approx(1 / 3)
    np.testing.assert_allclose(scores.interval_score(y, lo, hi, 80), [2 + 10 * 1, 2, 2 + 10 * 2])


@pytest.mark.parametrize("folder, expected", [
    ("results", {"AutoARIMA": (0.766, 0.146), "NHITS-Normal": (0.843, 0.152), "Chronos-T5-Small": (0.921, 0.191)}),
    ("results/etth2", {"AutoARIMA": (1.542, 0.157), "NHITS-Normal": (1.212, 0.119), "Chronos-T5-Small": (1.289, 0.133)}),
])
def test_zoo_mase_and_wql_from_the_saved_samples(folder, expected):
    name = "ETTh1" if folder == "results" else "ETTh2"
    y = pd.read_csv(ROOT / "data" / f"{name}.csv")["OT"].to_numpy()
    for model, (mase_mean, wql_mean) in expected.items():
        saved = np.load(ROOT / folder / f"{model.lower().replace('-', '_')}_samples.npz")
        m, w = [], []
        for origin in (11520, 11616, 11712):
            actual, point, samples = y[origin:origin + 96], saved[f"point_{origin}"], saved[f"samples_{origin}"]
            m.append(scores.mase(actual, point, y[:origin], 24))
            w.append(scores.wql(actual, scores.quantiles_from_samples(samples)))
        assert round(float(np.mean(m)), 3) == mase_mean
        assert round(float(np.mean(w)), 3) == wql_mean
