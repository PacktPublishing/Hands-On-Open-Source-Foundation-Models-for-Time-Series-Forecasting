# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Forgetting and robust fine-tuning (Notebook 10): cross-dataset scoring, WiSE-FT, replay and one global model.

Everything here reuses the chapter's protocol: each dataset keeps its own cut, its own training rows and its own
validation windows, so a model trained on several datasets still sees nothing after any dataset's cut.

    run_robust(key, ["D1"], strategy="full", wise=True, score_on=["D3", "B1", "B2"])    forgetting + WiSE-FT
    run_robust(key, ["D1"], strategy="full", replay=(["D3", "B1", "B2"], 0.25), ...)   replay
    run_robust(key, ["D1", "D3", "B1", "B2"], strategy="full", name="global")          one model for all

WiSE-FT (Wortsman et al., 2022) mixes the pretrained weights theta_0 and the fine-tuned weights theta_1,
theta(alpha) = (1 - alpha) theta_0 + alpha theta_1, and picks alpha on the validation windows. Replay mixes a share
of windows from other domains into every training batch (Rolnick et al., 2019).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .protocol import assert_no_leakage, make_protocol
from .runner import (QCOLS, fine_tune, forecast_rows, label, prepare_data, seed_everything, set_threads,
                     validation_wql, versions)
from .windows import Windows


def concat_windows(parts: list[Windows]) -> Windows:
    """Stack windows of different context and target lengths: contexts left-padded, targets right-padded (NaN)."""
    L = max(p.context.shape[-1] for p in parts)
    H = max(p.target.shape[-1] for p in parts)
    C = max(p.context.shape[1] for p in parts)
    ctx, tgt, who = [], [], []
    for p in parts:
        c = np.full((len(p), C, L), np.nan, np.float32)
        c[:, :p.context.shape[1], L - p.context.shape[-1]:] = p.context
        t = np.full((len(p), C, H), np.nan, np.float32)
        t[:, :p.target.shape[1], :p.target.shape[-1]] = p.target
        ctx.append(c)
        tgt.append(t)
        who += list(p.series)
    return Windows(np.concatenate(ctx), np.concatenate(tgt), who)


class MixedSampler:
    """Draws each batch from several samplers: the number of windows from each is multinomial with ``weights``."""

    def __init__(self, samplers, weights, seed=0):
        self.samplers, self.w = samplers, np.asarray(weights, float) / np.sum(weights)
        self.rng = np.random.default_rng(seed)

    def sample(self, n):
        counts = self.rng.multinomial(n, self.w)
        return concat_windows([s.sample(int(c)) for s, c in zip(self.samplers, counts) if c > 0])


def _data(adapter, roots, cfg, dataset):
    from ch03_zeroshot.data import input_plan, load_frame, load_manifest

    frame, manifest = load_frame(roots.ch3, dataset), load_manifest(roots.ch3, dataset)
    prot = make_protocol(frame, manifest, cfg)
    assert_no_leakage(prot, frame, manifest)
    plan = input_plan(roots.ch3, dataset, adapter.capabilities())
    sampler, val = prepare_data(adapter, frame, manifest, plan, prot, int(cfg["seed"]))
    return {"frame": frame, "manifest": manifest, "prot": prot, "plan": plan, "sampler": sampler, "val": val}


def wise_state(theta0: dict, theta1: dict, alpha: float) -> dict:
    return {k: ((1 - alpha) * theta0[k] + alpha * theta1[k]) if theta0[k].is_floating_point() else theta1[k]
            for k in theta1}


def _write(df, root4, sub, dataset, name, mode="full"):
    out = Path(root4) / "results" / (sub + ("_smoke" if mode == "quick" else "")) / dataset / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def run_robust(key, train_on, roots, cfg, strategy="full", name=None, wise=False, score_on=(), replay=None,
               mode="full", steps=None, adapter=None, log=print):
    """Train ``key`` with ``strategy`` on the datasets ``train_on`` (several = one global model) and store:

    * results/forecasts/<d>/<name>.csv for every training dataset d (the test windows of each);
    * with ``wise``: results/forecasts_wise/<d>/<key>__wise_a<alpha>.csv for every alpha of the grid, and the
      alpha with the lowest validation score as results/forecasts/<d>/<key>__wise_ft.csv;
    * results/forecasts_cross/<d>/<name>_from_<train>.csv for every dataset d in ``score_on`` (forgetting);
    * the run record in results/runs/<train_on[0]>/<name>.json.
    replay: (datasets, share): that share of every batch comes from those datasets' training rows.
    """
    from .adapters import get_adapter

    set_threads()
    seed_everything(int(cfg["seed"]))
    adapter = adapter or get_adapter(key).load()
    main = train_on[0]
    data = {d: _data(adapter, roots, cfg, d) for d in dict.fromkeys([*train_on, *(replay[0] if replay else [])])}
    name = name or label(key, strategy + ("_replay" if replay else ""))
    if len(train_on) > 1:                     # one global model: equal shares, validation on every dataset
        sampler = MixedSampler([data[d]["sampler"] for d in train_on], [1] * len(train_on), int(cfg["seed"]))
        val = concat_windows([data[d]["val"] for d in train_on])
    elif replay:
        others, share = replay
        sampler = MixedSampler([data[main]["sampler"], *[data[d]["sampler"] for d in others]],
                               [1 - share, *[share / len(others)] * len(others)], int(cfg["seed"]))
        val = data[main]["val"]
    else:
        sampler, val = data[main]["sampler"], data[main]["val"]
    if mode == "quick":                       # quick checks forecast the fixed-origin window of two horizons only
        for d in data.values():
            d["manifest"] = quick_rows(d["manifest"])
    m = data[main]
    base = adapter.network()
    theta0 = {k: v.detach().clone() for k, v in base.state_dict().items()}
    log(f"{adapter.name} | {name}: trained on {', '.join(train_on)}"
        + (f" with {int(100 * replay[1])}% replay from {', '.join(replay[0])}" if replay else ""))
    net, record = fine_tune(adapter, m["frame"], m["manifest"], m["plan"], m["prot"], cfg, strategy, mode=mode,
                            steps=steps, log=log, data=(sampler, val))
    theta1 = {k: v.detach().clone() for k, v in net.state_dict().items()}
    record.update(model=key, name=adapter.name, label=name, trained_on=list(train_on), mode=mode,
                  replay={"datasets": replay[0], "share": replay[1]} if replay else None, versions=versions())
    try:
        adapter.set_network(net)
        for d in train_on:
            seed_everything(int(cfg["seed"]))
            df, _ = forecast_rows(adapter, data[d]["frame"], data[d]["manifest"], data[d]["plan"], name, d)
            stored = Path(roots.ch4) / "results" / ("forecasts_smoke" if mode == "quick" else "forecasts") / d / f"{name}.csv"
            if len(train_on) == 1 and not replay and stored.exists():
                # the same run as the stored one (same seed, same windows): check it instead of overwriting it
                old = pd.read_csv(stored)
                record["max_abs_difference_to_stored_run"] = float(np.nanmax(np.abs(
                    old["y_pred"].to_numpy(float) - df["y_pred"].to_numpy(float)))) if len(old) == len(df) else None
            else:
                _write(df, roots.ch4, "forecasts", d, name, mode=mode)
        if wise:
            rows = []
            for a in cfg["wise_ft_grid"]:
                net.load_state_dict(wise_state(theta0, theta1, float(a)))
                v = validation_wql(adapter, m["frame"], m["plan"], m["prot"], main)
                tag = f"{key}__wise_a{int(round(100 * a)):03d}"
                df, _ = forecast_rows(adapter, m["frame"], m["manifest"], m["plan"], tag, main)
                _write(df, roots.ch4, "forecasts_wise", main, tag, mode=mode)
                rows.append({"alpha": float(a), "validation_score": v, "label": tag})
                log(f"  WiSE-FT alpha {a:.2f}: validation score {v:.4f}")
            best = min(rows, key=lambda r: r["validation_score"])
            net.load_state_dict(wise_state(theta0, theta1, best["alpha"]))
            df, _ = forecast_rows(adapter, m["frame"], m["manifest"], m["plan"], f"{key}__wise_ft", main)
            _write(df, roots.ch4, "forecasts", main, f"{key}__wise_ft", mode=mode)
            record["wise_ft"] = {"grid": rows, "chosen_alpha": best["alpha"]}
            for d in score_on:
                dd = data_d(adapter, roots, cfg, d)
                rows = quick_rows(dd["manifest"]) if mode == "quick" else dd["manifest"]
                df, _ = forecast_rows(adapter, dd["frame"], rows, dd["plan"], f"{key}__wise_ft_from_{main}", d)
                _write(df, roots.ch4, "forecasts_cross", d, f"{key}__wise_ft_from_{main}", mode=mode)
            net.load_state_dict(theta1)
            wrec = {**{k: record[k] for k in ("model", "name", "trained_on", "mode", "versions")},
                    "label": f"{key}__wise_ft", "strategy": "wise_ft", "wise_ft": record["wise_ft"],
                    "parameters": {"trainable": 0}, "train": {}, "dataset": main}
            runs = Path(roots.ch4) / "results" / ("runs_smoke" if mode == "quick" else "runs") / main
            runs.mkdir(parents=True, exist_ok=True)
            (runs / f"{key}__wise_ft.json").write_text(json.dumps(wrec, indent=1, default=str))
        for d in score_on:
            dd = data_d(adapter, roots, cfg, d)
            seed_everything(int(cfg["seed"]))
            rows = quick_rows(dd["manifest"]) if mode == "quick" else dd["manifest"]
            df, _ = forecast_rows(adapter, dd["frame"], rows, dd["plan"], f"{name}_from_{main}", d)
            _write(df, roots.ch4, "forecasts_cross", d, f"{name}_from_{main}", mode=mode)
            log(f"  forecast {d}'s test windows with the model trained on {main}")
    finally:
        adapter.set_network(base)
    record["score_on"] = list(score_on)
    record["finished_utc"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    # plain runs repeat a stored run, so their records go to runs_robust/ (the stored record stays as it is)
    sub = "runs" if (len(train_on) > 1 or replay) else "runs_robust"
    runs = Path(roots.ch4) / "results" / (sub + ("_smoke" if mode == "quick" else "")) / main
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{name}.json").write_text(json.dumps(record, indent=1, default=str))
    return record


_DATA = {}


def data_d(adapter, roots, cfg, dataset):
    """Frame, manifest and plan of a dataset that is only forecast (cached)."""
    from ch03_zeroshot.data import input_plan, load_frame, load_manifest

    k = (adapter.key, dataset)
    if k not in _DATA:
        _DATA[k] = {"frame": load_frame(roots.ch3, dataset), "manifest": load_manifest(roots.ch3, dataset),
                    "plan": input_plan(roots.ch3, dataset, adapter.capabilities())}
    return _DATA[k]


def quick_rows(manifest):
    """The rows a quick check forecasts: the fixed-origin window of the two shortest horizons."""
    return manifest[manifest["primary"] & manifest["horizon"].isin(sorted(manifest["horizon"].unique())[:2])]
