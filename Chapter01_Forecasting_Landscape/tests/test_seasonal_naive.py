"""Seasonal-naive reference row: book values, no look-ahead, read-only default."""
import hashlib

import numpy as np
import pytest

from ch01_forecasting import run_zoo, seasonal_naive


def hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for name in ('data', 'results', 'figures')
            for path in (root / name).rglob('*') if path.is_file()}


def test_rule_repeats_the_last_season():
    history = np.arange(30.)
    np.testing.assert_array_equal(seasonal_naive.seasonal_naive(history, horizon=50, season=24),
                                  np.resize(history[-24:], 50))
    with pytest.raises(ValueError):
        seasonal_naive.seasonal_naive(np.ones(10))


def test_scores_match_table_1_3():
    per_origin = seasonal_naive.score_origins(run_zoo.load_data(download=False))
    assert list(per_origin.origin_index) == list(run_zoo.ORIGINS)
    np.testing.assert_allclose(per_origin.CRPS, per_origin.MAE, rtol=1e-12)
    means = per_origin[['MAE', 'sMAPE_percent', 'CRPS']].mean()
    assert round(means.MAE, 3) == 2.287
    assert round(means.sMAPE_percent, 2) == 23.11


def test_forecast_ignores_future_targets():
    frame = run_zoo.load_data(download=False)
    changed = frame.copy()
    origin = run_zoo.ORIGINS[0]
    changed.loc[origin:, 'y'] += 100
    before = seasonal_naive.seasonal_naive(frame.y.iloc[:origin].to_numpy())
    after = seasonal_naive.seasonal_naive(changed.y.iloc[:origin].to_numpy())
    np.testing.assert_array_equal(before, after)


def test_default_is_read_only_and_saving_needs_a_fresh_folder(tmp_path):
    before = hashes(run_zoo.ROOT)
    assert seasonal_naive.main([]) is None
    output = seasonal_naive.main(['--output-dir', str(tmp_path / 'sn')])
    assert (output / 'seasonal_naive_metrics.csv').is_file()
    assert hashes(run_zoo.ROOT) == before
    with pytest.raises(SystemExit):
        seasonal_naive.main(['--output-dir', str(run_zoo.ROOT / 'results')])
