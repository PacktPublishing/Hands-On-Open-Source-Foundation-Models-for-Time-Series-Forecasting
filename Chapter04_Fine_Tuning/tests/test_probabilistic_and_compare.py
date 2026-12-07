"""Interval scores and the Diebold-Mariano test on hand-checked cases."""
import numpy as np
from conftest import ROOTS  # noqa: F401

from ch04_finetune.compare import dm_test
from ch04_finetune.probabilistic import interval_metrics, pinball


def test_pinball():
    assert np.isclose(pinball(np.array([10.0]), np.array([8.0]), 0.9)[0], 0.9 * 2)
    assert np.isclose(pinball(np.array([10.0]), np.array([12.0]), 0.9)[0], 0.1 * 2)


def test_interval_score_by_hand():
    y = np.array([0.0, 5.0, 12.0])
    lo, hi = np.zeros(3) + 1, np.zeros(3) + 10
    r = interval_metrics(y, lo, hi, alpha=0.2, scale=1.0)
    # widths 9 each; penalties: (1-0)*10 = 10 for y below, (12-10)*10 = 20 for y above
    assert np.isclose(r["MSIS"], (27 + 10 + 20) / 3) and np.isclose(r["coverage_80"], 1 / 3)


def test_dm_sign_and_size():
    rng = np.random.default_rng(0)
    e_good = rng.normal(0, 1, 400)
    e_bad = rng.normal(0, 2, 400)
    stat, p = dm_test(e_good, e_bad, h=1, power=2)
    assert stat < 0 and p < 0.01
    stat, p = dm_test(e_good, e_good + rng.normal(0, 1e-3, 400), h=1)
    assert p > 0.05
