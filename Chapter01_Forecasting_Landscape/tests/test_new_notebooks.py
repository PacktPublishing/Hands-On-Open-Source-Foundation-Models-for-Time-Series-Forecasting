"""Offline checks of the code and saved results behind Notebooks 00 and 02 to 07."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ch01_forecasting.benchmarks import GIFT_MODELS, geometric_mean, gift_ratios, gift_sources, score_monash
from ch01_forecasting.data import DATASETS, MONASH, load_monash
from ch01_forecasting.scaling import fitted_models, loglog_slope, order, subset
from ch01_forecasting.scores import TAUS, diebold_mariano, quantile_rank, smape

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("[0-9][0-9]_*.ipynb"))


# ------------------------------------------------------------------ scores
def test_smape_is_asymmetric_for_the_same_absolute_error():
    assert smape([10.0], [10.0]) == 0
    assert smape([10.0], [8.0]) > smape([10.0], [12.0])      # too low costs more than too high


def test_quantile_rank_counts_quantiles_below_the_outcome():
    q = np.tile(np.arange(1, 10, dtype=float)[:, None], (1, 3))   # quantiles 1..9 for three targets
    assert quantile_rank([0.5, 4.5, 9.5], q).tolist() == [0, 4, 9]


def test_diebold_mariano_sign_and_independence():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500) ** 2
    stat, p = diebold_mariano(a, a + 0.5, lag=0)
    assert stat < 0 and p < 1e-6                              # a has the smaller losses
    b = rng.normal(size=500) ** 2
    stat, p = diebold_mariano(a, b, lag=10)
    assert abs(stat) < 3 and p > 0.003


def test_diebold_mariano_lag_widens_the_variance_for_correlated_losses():
    rng = np.random.default_rng(1)
    d = np.convolve(rng.normal(size=600), np.ones(24) / 24, mode="valid") + 0.05
    assert abs(diebold_mariano(d, np.zeros_like(d), 0)[0]) > abs(diebold_mariano(d, np.zeros_like(d), 48)[0])


# ------------------------------------------------------------------ data
@pytest.mark.parametrize("name", MONASH)
def test_monash_split_holds_out_one_horizon_per_series(name):
    history, test, info = load_monash(name, ROOT)
    assert test.groupby("unique_id").size().eq(info.horizon).all()
    assert set(history["unique_id"]) == set(test["unique_id"])
    last = history.groupby("unique_id")["ds"].max()
    first = test.groupby("unique_id")["ds"].min()
    assert (last.loc[first.index] < first).all()               # no test value in the history


def test_series_counts_of_the_three_monash_datasets():
    counts = {name: load_monash(name, ROOT)[0]["unique_id"].nunique() for name in MONASH}
    assert counts == {"M4 hourly": 414, "Hospital": 767, "Tourism monthly": 366}
    assert [DATASETS[n].in_chronos_training for n in MONASH] == [True, False, False]


# ------------------------------------------------------------------ GIFT-Eval
def test_gift_files_match_their_checksums():
    assert gift_sources(ROOT).is_dir()                         # raises if any file differs from SHA256SUMS


def test_gift_panorama_values():
    ratios = gift_ratios(ROOT)
    assert ratios.groupby("model")["configuration"].nunique().eq(97).all()
    assert len(GIFT_MODELS) == 24
    pano = ratios.groupby("model")[["MASE ratio", "WQL ratio"]].agg(geometric_mean)
    assert pano.loc["Seasonal naive"].tolist() == pytest.approx([1.0, 1.0])
    assert pano.loc["Chronos-3-Small"].tolist() == pytest.approx([0.651, 0.441], abs=5e-4)
    assert pano.loc["Chronos-Bolt-Small"].tolist() == pytest.approx([0.822, 0.577], abs=5e-4)
    assert pano.loc["AutoETS", "WQL ratio"] == pytest.approx(7.489, abs=5e-3)


def test_geometric_mean_treats_halving_and_doubling_alike():
    assert geometric_mean([0.5, 2.0]) == pytest.approx(1.0)


# ------------------------------------------------------------------ Monash scoring and scaling
def test_point_only_forecasts_get_no_probabilistic_scores():
    history = pd.DataFrame({"unique_id": "a", "ds": np.arange(30), "y": np.tile(np.arange(1.0, 13.0), 3)[:30] + 0.1 * np.arange(30)})
    test = pd.DataFrame({"unique_id": "a", "ds": np.arange(30, 42), "y": np.arange(1.0, 13.0)})

    class Info:
        season, horizon = 12, 12

    point = np.arange(1.0, 13.0)
    s = score_monash(history, test, {"m": {"a": (point, np.full((9, 12), np.nan))}}, Info)
    assert s["MASE"].iloc[0] == 0 and s[["WQL", "coverage 80%", "quantile loss"]].isna().all(axis=None)


def test_scaling_subsets_are_nested_and_reproducible():
    history, test, _ = load_monash("Hospital", ROOT)
    ids = order(history)
    assert (ids == order(history)).all() and len(ids) == 767
    h10, _ = subset(history, test, ids[:10])
    h100, t100 = subset(history, test, ids[:100])
    assert set(h10["unique_id"].astype(str)) <= set(h100["unique_id"].astype(str))
    assert t100["unique_id"].nunique() == 100


def test_fitted_models_and_slope():
    assert [fitted_models(k, 767) for k in ("local", "global", "zero-shot")] == [767, 1, 0]
    n = np.array([10, 100, 1000])
    assert loglog_slope(n, 0.02 * n) == pytest.approx(1.0)
    assert loglog_slope(n, np.full(3, 5.0)) == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------------ saved results
@pytest.mark.parametrize("key, models", [("nb02", 8), ("nb03", 5), ("nb04", 4)])
def test_saved_forecasts_cover_both_transformers_and_three_windows(key, models):
    fc = pd.read_csv(ROOT / "results" / f"{key}_forecasts.csv")
    assert fc["model"].nunique() == models
    assert len(fc) == models * 2 * 3 * 96
    assert set(fc["data"]) == {"ETTh1", "ETTh2"}
    assert sorted(fc["origin"].unique()) == [11520, 11616, 11712]
    q = fc[[f"q{t:.1f}" for t in TAUS]].dropna().to_numpy()
    assert (np.diff(q, axis=1) >= -1e-9).all()                   # stored quantiles are sorted


@pytest.mark.parametrize("name", ["nb00_reading_the_data", "nb01_forecasting_zoo", "nb02_statistical_models",
                                  "nb03_gradient_boosting", "nb04_neural_forecasters",
                                  "nb05_point_and_probabilistic", "nb06_benchmarks", "nb07_scaling"])
def test_notebook_summaries_are_valid_json(name):
    text = (ROOT / "results" / f"{name}.json").read_text()
    assert "NaN" not in text
    json.loads(text)


# ------------------------------------------------------------------ notebooks
MATH = re.compile(r"\$\$(.+?)\$\$|(?<![\\$])\$(?!\$)(.+?)(?<![\\])\$", re.S)
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
SPECIAL = ("\\mathcal", "\\mathbb", "\\mathfrak", "\\mathscr", "\\mathbf", "\\boldsymbol", "\\bm")


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name[:2])
def test_notebook_maths_renders_everywhere(notebook):
    cells = json.loads(notebook.read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] != "markdown":
            continue
        text = CODE.sub(" ", "".join(cell["source"]))
        for m in MATH.finditer(text):
            tex = m.group(1) or m.group(2)
            assert not any(re.search(re.escape(s) + r"(?![A-Za-z])", tex) for s in SPECIAL), tex
            assert "\\underbrace" not in tex and "\\overbrace" not in tex and "\\\\" not in tex, tex
            assert not any(t in tex for t in ("\\{", "\\}", "\\;", "\\!")), tex


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name[:2])
def test_notebooks_are_executed_without_errors_and_placeholders(notebook):
    cells = json.loads(notebook.read_text())["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert all(c.get("execution_count") for c in code_cells)
    assert not any(o.get("output_type") == "error" for c in code_cells for o in c.get("outputs", []))
    assert not any(re.fullmatch(r"[A-Z]+_TEXT", "".join(c["source"]).strip()) for c in cells)
    assert not any("\u2014" in "".join(c["source"]) for c in cells if c["cell_type"] == "markdown")   # no em dashes
