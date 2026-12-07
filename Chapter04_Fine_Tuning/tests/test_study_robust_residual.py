"""Study tables, robust fine-tuning helpers and the residual covariate adapters (no model downloads)."""
import numpy as np
import pandas as pd
import torch
from conftest import ROOTS  # noqa: F401  (puts both chapters' code on the path)

from ch04_finetune.report import AutoNames, display_name
from ch04_finetune.residual import RidgeAdapter, _features
from ch04_finetune.robust import MixedSampler, quick_rows, wise_state
from ch04_finetune.study import (deployable, deployed, ensemble_forecasts, training_rows,
                                 validation_score)
from ch04_finetune.windows import WindowSampler


def _fc(model, shift, quantiles=True):
    rows = []
    for w in (1, 2):
        for step in (1, 2, 3):
            r = {"dataset": "D1", "model": model, "series": "temp", "horizon": 3, "window": w, "step": step,
                 "ds": f"2026-01-0{step}", "y_true": 10.0, "y_pred": 10.0 + shift}
            if quantiles:
                r.update({f"q{q}": 10.0 + shift + (q - 50) / 100 for q in range(10, 100, 10)})
            rows.append(r)
    return pd.DataFrame(rows)


def test_ensembles_average_points_and_quantiles():
    fc = pd.concat([_fc("a", 1.0), _fc("b", 3.0), _fc("c", 8.0, quantiles=False)], ignore_index=True)
    mean = ensemble_forecasts(fc, ["a", "b"], "ens")
    assert np.allclose(mean["y_pred"], 12.0) and np.allclose(mean["q50"], 12.0) and (mean["model"] == "ens").all()
    w = ensemble_forecasts(fc, ["a", "b"], "w", weights={"a": 3, "b": 1})
    assert np.allclose(w["y_pred"], 11.5)
    med = ensemble_forecasts(fc, ["a", "b", "c"], "med", how="median")
    assert np.allclose(med["y_pred"], 13.0) and "q50" not in med.columns     # c has no quantiles
    assert len(med) == 6 and np.allclose(med["y_true"], 10.0)


def test_deployed_run_is_the_lowest_validation_score_among_deployable_runs():
    runs = {("D1", "m__zero_shot"): {"validation_wql": {"fine_tuned": 0.20}},
            ("D1", "m__full"): {"validation_wql": {"fine_tuned": 0.18}},
            ("D1", "m__lora_lr1e-3"): {"validation_wql": {"fine_tuned": 0.10}},     # a study run: never deployed
            ("D1", "m__bias_corrected"): {},                                        # no honest validation score
            ("D3", "m__full"): {"validation_wql": {"fine_tuned": 0.01}}}
    assert set(deployable(runs, "D1", "m")) == {"m__zero_shot", "m__full", "m__bias_corrected"}
    assert deployed(runs, "D1", "m") == "m__full"
    assert validation_score(runs[("D1", "m__bias_corrected")]) is None


def test_budget_table_reads_years_from_the_protocol(monkeypatch):
    import ch04_finetune.study as study

    # Chapter 3's aggregation needs every metric column; a plain mean is enough to test the table itself
    monkeypatch.setattr(study, "summary", lambda s, metrics, by: s.groupby(list(by))[list(metrics)].mean().reset_index())
    assert training_rows({"protocol": {"training rows": "2012-10-14 to 2025-02-07 (4,500)"}}) == 4500
    sc = []
    for m, e in [("m__zero_shot", 1.0), ("m__full_last1y", 0.5)]:
        for h in (7, 14):
            sc.append({"dataset": "D1", "model": m, "series": "temp", "horizon": h, "window": 1, "MASE": e,
                       "RMSE": e, "WQL": e, "coverage_80": 0.8})
    runs = {("D1", "m__full_last1y"): {"protocol": {"training rows": "x (365)"}, "kept": "fine-tuned weights",
                                       "validation_wql": {"fine_tuned": 0.3}},
            ("D1", "m__zero_shot"): {"protocol": {"training rows": "x (4,500)"}, "kept": "zero-shot"}}
    t = study.budget_table(pd.DataFrame(sc), runs, "D1", [("full", "m__zero_shot"), ("full", "m__full_last1y")])
    assert np.isclose(t.loc[1, "years of training data"], 365 / 365.25) and bool(t.loc[1, "fine-tuned weights kept"])
    assert np.isclose(t.loc[1, "MASE"], 0.5)


def test_wise_ft_interpolates_and_keeps_integer_buffers():
    a = {"w": torch.zeros(3), "n": torch.tensor([1])}
    b = {"w": torch.ones(3), "n": torch.tensor([7])}
    assert torch.allclose(wise_state(a, b, 0.0)["w"], a["w"]) and torch.allclose(wise_state(a, b, 1.0)["w"], b["w"])
    assert torch.allclose(wise_state(a, b, 0.25)["w"], torch.full((3,), 0.25)) and wise_state(a, b, 0.25)["n"].item() == 7


def test_mixed_sampler_draws_the_replay_share():
    s1 = WindowSampler([np.zeros((1, 500), np.float32)], context=32, target=8, min_past=16, seed=0)
    s2 = WindowSampler([np.ones((1, 500), np.float32)], context=32, target=8, min_past=16, seed=0)
    w = MixedSampler([s1, s2], [0.75, 0.25], seed=0).sample(4000)
    share = np.nanmean(w.target[:, 0, 0])            # windows from s2 are all ones
    assert abs(share - 0.25) < 0.03


def test_quick_rows_keep_the_fixed_origin_of_two_horizons():
    m = pd.DataFrame({"horizon": [7, 7, 14, 30, 7], "primary": [True, False, True, True, True]})
    q = quick_rows(m)
    assert set(q["horizon"]) == {7, 14} and q["primary"].all()


def test_residual_features_use_only_what_is_known_at_the_origin():
    idx = pd.date_range("2020-01-01", periods=100, freq="D")
    frame = pd.DataFrame({"y": np.arange(100.0), "past": np.arange(100.0) * 10, "cal": np.arange(100.0) % 7}, index=idx)
    t, H = 60, 5
    X = _features(frame, t, H, ["past"], ["cal"], "daily")
    assert X.shape == (H, 4)
    assert (X[:, 1] == frame["past"].iloc[t - 1]).all()                       # past-only covariate at t - 1
    assert X[0, 2] == frame["past"].iloc[t - 1] - frame["past"].iloc[t - 1 - 30]
    assert list(X[:, 3]) == list(frame["cal"].iloc[t:t + H])                  # calendar at each target step


def test_ridge_adapter_recovers_a_linear_error():
    rng = np.random.default_rng(0)
    n, H = 400, 3
    x = rng.normal(size=(n, H, 1))
    X = np.concatenate([np.broadcast_to(np.arange(1, H + 1)[None, :, None], (n, H, 1)), x], axis=2)
    E = 2.0 * x[..., 0] + 0.5
    pred = RidgeAdapter(lam=1e-6).fit(X, E).predict(X)
    assert np.abs(pred - E).max() < 1e-3


def test_display_names_of_study_runs():
    names = AutoNames({"chronos-bolt": "Chronos-Bolt (small)"})
    assert names["chronos-bolt__lora_r2"] == "Chronos-Bolt (small) · LoRA (rank 2)"
    assert names["chronos-bolt__full_last5y"] == "Chronos-Bolt (small) · full fine-tune (last 5 years)"
    assert display_name("ensemble__deployed_median", {}) == "Ensemble · deployed runs, median"
    assert names.get("chronos-bolt") == "Chronos-Bolt (small)"


def test_a_tie_on_validation_deploys_the_zero_shot_model():
    runs = {("D1", "m__full"): {"validation_wql": {"fine_tuned": 0.18}},
            ("D1", "m__zero_shot"): {"validation_wql": {"fine_tuned": 0.18}},
            ("D1", "m__bitfit"): {"validation_wql": {"fine_tuned": 0.18}}}
    assert deployed(runs, "D1", "m") == "m__zero_shot"


def test_a_run_whose_steps_never_beat_zero_shot_is_recognised():
    from ch04_finetune.runner import _no_step_kept

    assert _no_step_kept({"train": {"best_step": 0}})
    assert not _no_step_kept({"train": {"best_step": 25}})
    # two branches (TTM): the run kept trained weights if either branch moved
    assert _no_step_kept({"train": {"best_step": 0, "branches": {"48": {"best_step": 0}, "96": {"best_step": 0}}}})
    assert not _no_step_kept({"train": {"best_step": 0, "branches": {"48": {"best_step": 0}, "96": {"best_step": 10}}}})


def test_score_cache_rescores_a_forecast_file_when_its_content_changes(tmp_path, monkeypatch):
    import os

    import ch04_finetune.report as report

    calls = []

    def fake_score(fc, root3):
        calls.append(sorted(fc["model"].unique()))
        return (fc.assign(MASE=(fc["y_pred"] - fc["y_true"]).abs())
                .groupby(["dataset", "model", "series", "horizon", "window"], as_index=False)["MASE"].mean())

    monkeypatch.setattr(report, "score", fake_score)
    d = tmp_path / "results" / "forecasts" / "D1"
    d.mkdir(parents=True)
    _fc("a", 1.0).to_csv(d / "a.csv", index=False)
    _fc("b", 2.0).to_csv(d / "b.csv", index=False)
    first = report.scores_cached(None, tmp_path)
    assert calls == [["a", "b"]] and "source_md5" not in first.columns
    report.scores_cached(None, tmp_path, datasets=["D1"])
    assert len(calls) == 1                                          # nothing changed: nothing rescored
    _fc("a", 5.0).to_csv(d / "a.csv", index=False)                  # new content ...
    cache = tmp_path / "results" / "tables" / "scores_per_forecast.csv"
    os.utime(d / "a.csv", (0, 0))                                   # ... with a file time older than the cache
    out = report.scores_cached(None, tmp_path)
    assert calls[-1] == ["a"] and cache.exists()
    assert np.allclose(out.loc[out["model"] == "a", "MASE"], 5.0)
    assert np.allclose(out.loc[out["model"] == "b", "MASE"], 2.0)
