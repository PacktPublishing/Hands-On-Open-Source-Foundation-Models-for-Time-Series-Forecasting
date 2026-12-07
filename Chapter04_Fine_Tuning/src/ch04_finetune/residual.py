# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Residual covariate adapters (strategy S7b, Notebook 11): learn the frozen model's errors from the covariates.

The foundation model stays frozen. At many forecast origins t before the cut it forecasts the next H steps from
the target's history alone; its errors e_{t,h} = y_{t+h} - yhat_{t,h} are the training targets of a small model
that sees what the foundation model cannot: the covariates. For each step h,

    e_{t,h} = a_h + b_h' x_t + c_h' z_{t+h} + noise,

where x_t are the past-only covariates at the origin (their last value and their change over the last season
fraction) and z_{t+h} the known-future covariates at the forecast step (calendar terms, day length). The corrected
forecast is yhat_{t,h} + ehat_{t,h}; every quantile moves by the same amount. With no covariates (b = c = 0) the
adapter is a per-step bias correction learned from many origins. A LightGBM version pools all steps (h is a
feature) and can learn non-linear effects.

Leakage rules: an origin is used for training only if its whole target window ends before the validation
windows (for choosing the penalty) or before the cut (for the final fit); covariates are read at or before the
origin, except known-future ones, which are known by construction (Chapter 3, Notebook 02).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .protocol import assert_no_leakage, make_protocol
from .runner import QCOLS, TAUS, forecast_rows, label, seed_everything, set_threads, versions

STEP = {"daily": 5, "monthly": 1}          # spacing of training origins
CHANGE = {"daily": 30, "monthly": 3}       # window of the "recent change" feature of past-only covariates


def _base_forecasts(adapter, frame, targets, origins, H, cap, freq):
    """The frozen model's median forecasts (n_origins, n_targets, H) from the target history before each origin."""
    from ch03_zeroshot.models.base import SeriesInput

    out = np.full((len(origins), len(targets), H), np.nan)
    inputs, where = [], []
    for i, t in enumerate(origins):
        for j, c in enumerate(targets):
            y = frame[c].iloc[max(0, t - cap):t].to_numpy(float)
            inputs.append(SeriesInput(item_id=f"{c}@{t}", target=y, freq=freq, start=frame.index[max(0, t - cap)]))
            where.append((i, j))
    for k in range(0, len(inputs), 256):
        for (i, j), o in zip(where[k:k + 256], adapter.zs.predict(inputs[k:k + 256], H, taus=TAUS)):
            out[i, j] = np.asarray(o.mean, float)[:H]
    return out


def _features(frame, t, h_steps, past, known, grain):
    """Feature rows for origin t (first forecast row) and steps 1..H: past-only at t-1, known-future at t+h-1."""
    rows = []
    k = CHANGE[grain]
    xp = [frame[c].iloc[t - 1] for c in past] + [frame[c].iloc[t - 1] - frame[c].iloc[max(0, t - 1 - k)] for c in past]
    for h in range(1, h_steps + 1):
        z = [frame[c].iloc[t + h - 1] for c in known] if t + h - 1 < len(frame) else [np.nan] * len(known)
        rows.append([h, *xp, *z])
    return np.asarray(rows, float)


def _design(frame, origins, H, past, known, grain):
    return np.stack([_features(frame, t, H, past, known, grain) for t in origins])        # (n, H, F)


class RidgeAdapter:
    """One ridge regression per forecast step on standardised features (intercept unpenalised)."""

    def __init__(self, lam=1.0, use_covariates=True):
        self.lam, self.use = lam, use_covariates

    def fit(self, X, E):                       # X (n, H, F) with column 0 = step; E (n, H)
        n, H, F = X.shape
        self.coef = []
        for h in range(H):
            x, e = X[:, h, 1:] if self.use else np.zeros((n, 0)), E[:, h]
            ok = np.isfinite(e) & np.isfinite(x).all(axis=1)
            x, e = x[ok], e[ok]
            mu, sd = x.mean(0) if x.size else x, x.std(0) + 1e-9 if x.size else x
            xs = (x - mu) / sd if x.size else x
            A = xs.T @ xs + self.lam * len(e) * np.eye(xs.shape[1]) if x.size else np.zeros((0, 0))
            b = np.linalg.solve(A, xs.T @ (e - e.mean())) if x.size else np.zeros(0)
            self.coef.append((e.mean(), b, mu, sd))
        return self

    def predict(self, X):
        n, H, F = X.shape
        out = np.zeros((n, H))
        for h in range(H):
            a, b, mu, sd = self.coef[min(h, len(self.coef) - 1)]
            out[:, h] = a + (((X[:, h, 1:] - mu) / sd) @ b if self.use and len(b) else 0.0)
        return out


class LGBMAdapter:
    """One LightGBM model over all steps (the step is a feature)."""

    def __init__(self, **params):
        self.params = {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20,
                       "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1,
                       "random_state": 0, **params}

    def fit(self, X, E):
        from lightgbm import LGBMRegressor

        x, e = X.reshape(-1, X.shape[-1]), E.reshape(-1)
        ok = np.isfinite(e)
        self.m = LGBMRegressor(**self.params).fit(x[ok], e[ok])
        return self

    def predict(self, X):
        return self.m.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2])


def run_residual(key, dataset, roots, cfg, lams=(0.01, 0.1, 1.0, 10.0), mode="full", adapter=None, log=print):
    """Fit the ridge (penalty from the validation windows), the intercept-only and the LightGBM adapters on the
    frozen model's errors before the cut, and store the corrected test forecasts of each."""
    from ch03_zeroshot.data import YEAR_STEPS, context_cap, covariate_lists, input_plan, load_frame, load_manifest

    from .adapters import get_adapter

    set_threads()
    seed_everything(int(cfg["seed"]))
    root3, root4 = Path(roots.ch3), Path(roots.ch4)
    frame, manifest = load_frame(root3, dataset), load_manifest(root3, dataset)
    prot = make_protocol(frame, manifest, cfg)
    assert_no_leakage(prot, frame, manifest)
    adapter = adapter or get_adapter(key).load()
    adapter.zs.set_season_length(YEAR_STEPS[dataset])
    plan = input_plan(root3, dataset, adapter.capabilities())          # univariate: target history only
    known, past = covariate_lists(root3, dataset)
    grain = prot.grain
    H = int(manifest["horizon"].max())
    cap = context_cap(plan, adapter.zs.max_context) or 2048
    val_start = int(prot.val_rows["n_context"].min())
    lo = max(int(prot.min_past), 60)
    every = STEP[grain]
    origins_all = np.arange(lo, prot.cut - H + 1, every)
    origins_all = origins_all[origins_all >= max(lo, prot.cut - 4500 - H)]    # at most ~12 years of daily origins
    t0 = time.time()
    log(f"{adapter.name} | residual adapters | {dataset}: {len(origins_all)} training origins, horizon {H}")
    F_all = _base_forecasts(adapter, frame, plan["targets"], origins_all, H, cap, plan["freq"])
    Y_all = np.stack([[frame[c].iloc[t:t + H].to_numpy(float) for c in plan["targets"]] for t in origins_all])
    E_all = Y_all - F_all
    X_all = _design(frame, origins_all, H, past, known, grain)
    tr = origins_all + H <= val_start                        # for choosing the penalty: errors end before validation
    # validation windows: the frozen model's forecasts at Chapter 3's validation origins
    vrows = prot.val_rows
    vorig = vrows["n_context"].astype(int).to_numpy()
    Hv = int(vrows["n_test"].iloc[0])
    F_v = _base_forecasts(adapter, frame, plan["targets"], vorig, Hv, cap, plan["freq"])
    Y_v = np.stack([[frame[c].iloc[t:t + Hv].to_numpy(float) for c in plan["targets"]] for t in vorig])
    X_v = _design(frame, vorig, Hv, past, known, grain)
    record = {"model": key, "dataset": dataset, "label_base": label(key, "zero_shot"), "known_future": known,
              "past_only": past, "n_origins": int(len(origins_all)), "origin_spacing": every, "horizon": H,
              "validation": {}, "versions": versions()}
    fitted = {}
    for j, c in enumerate(plan["targets"]):
        mae0 = np.nanmean(np.abs(Y_v[:, j] - F_v[:, j]))
        scores = {}
        for lam in lams:
            m = RidgeAdapter(lam).fit(X_all[tr], E_all[tr, j])
            scores[lam] = float(np.nanmean(np.abs(Y_v[:, j] - F_v[:, j] - m.predict(X_v))))
        lam = min(scores, key=scores.get)
        m0 = RidgeAdapter(use_covariates=False).fit(X_all[tr], E_all[tr, j])
        mg = LGBMAdapter().fit(X_all[tr], E_all[tr, j])
        record["validation"][c] = {"mae_frozen": float(mae0), "mae_ridge_by_penalty": scores, "penalty": lam,
                                   "mae_intercept": float(np.nanmean(np.abs(Y_v[:, j] - F_v[:, j] - m0.predict(X_v)))),
                                   "mae_lgbm": float(np.nanmean(np.abs(Y_v[:, j] - F_v[:, j] - mg.predict(X_v))))}
        # final fits on every origin whose errors end before the cut
        fitted[c] = {"residual_ridge": RidgeAdapter(lam).fit(X_all, E_all[:, j]),
                     "residual_intercept": RidgeAdapter(use_covariates=False).fit(X_all, E_all[:, j]),
                     "residual_lgbm": LGBMAdapter().fit(X_all, E_all[:, j])}
        log(f"  {c}: validation MAE frozen {mae0:.4f}, ridge {scores[lam]:.4f} (penalty {lam}), "
            f"intercept {record['validation'][c]['mae_intercept']:.4f}, LightGBM {record['validation'][c]['mae_lgbm']:.4f}")
    # the frozen model's test forecasts (stored zero-shot run of the univariate twin, or recomputed)
    sub = "forecasts_smoke" if mode == "quick" else "forecasts"
    twin = {"D2": "D1", "D4": "D3"}.get(dataset, dataset)
    base_csv = root4 / "results" / sub / twin / f"{label(key, 'zero_shot')}.csv"
    if base_csv.exists():
        base = pd.read_csv(base_csv, parse_dates=["ds"])
    else:
        base, _ = forecast_rows(adapter, frame, manifest, plan, label(key, "zero_shot"), dataset)
    base["dataset"] = dataset
    origin_of = {(int(r.horizon), int(r.window)): int(r.n_context) for r in manifest.itertuples()}
    for strat in ("residual_ridge", "residual_intercept", "residual_lgbm"):
        df = base.copy()
        df["model"] = label(key, strat)
        for (s, h, w), g in df.groupby(["series", "horizon", "window"]):
            t = origin_of[(int(h), int(w))]
            X = _features(frame, t, int(h), past, known, grain)[None]
            shift = fitted[s][strat].predict(X)[0][: len(g)]
            idx = g.sort_values("step").index
            for col in ["y_pred", *[q for q in QCOLS if q in df.columns]]:
                df.loc[idx, col] = df.loc[idx, col].to_numpy(float) + shift
        out = root4 / "results" / sub / dataset / f"{label(key, strat)}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    record["seconds"] = round(time.time() - t0, 1)
    record["finished_utc"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    runs = root4 / "results" / ("runs_smoke" if mode == "quick" else "runs") / dataset
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{label(key, 'residual_adapters')}.json").write_text(json.dumps(record, indent=1, default=str))
    return record
