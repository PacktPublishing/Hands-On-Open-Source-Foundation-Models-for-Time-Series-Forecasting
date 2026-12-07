# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Fine-tune one model with one strategy on one dataset, then forecast every Chapter 3 test window.

Writes, in the same long layout as Chapter 3 (plus the nine quantiles):
    results/forecasts/<dataset>/<model>__<strategy>.csv
    results/runs/<model>__<strategy>.json     (training curve, chosen step, cost, protocol, versions)
Quick checks (``mode="quick"``) write to ``forecasts_smoke/`` and ``runs_smoke/`` and forecast only the
fixed-origin window of the two shortest horizons, as Chapter 3's quick checks do.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .adapters import get_adapter
from .protocol import assert_no_leakage, make_protocol
from .strategies import apply_strategy, count, head_only, merge_lora, snapshot
from .trainer import TrainConfig, train
from .windows import WindowSampler, validation_windows

TAUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
QCOLS = [f"q{int(round(100 * t))}" for t in TAUS]


def label(key: str, strategy: str) -> str:
    """Name of a fine-tuned run in every table: model key and strategy joined by two underscores."""
    return f"{key}__{strategy}"


def set_threads():
    """CH04_THREADS (or CH03_THREADS) limits PyTorch's CPU threads, for running several notebooks at once."""
    n = os.environ.get("CH04_THREADS") or os.environ.get("CH03_THREADS")
    if n:
        import torch

        torch.set_num_threads(int(n))


def seed_everything(seed: int):
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_for(cfg: dict, kind: str) -> float:
    lr = cfg["trainer"]["lr"]
    return float({"none": 0.0, "full": lr["full"], "lpft": lr["full"], "last_k": lr["partial"],
                  "bitfit": lr["bitfit"], "head": lr["head"], "lora": lr["lora"],
                  "added": lr.get("added", lr["head"])}[kind])


def train_config(cfg: dict, kind: str, mode: str, steps: int | None = None, **over) -> TrainConfig:
    t = cfg["trainer"]
    return TrainConfig(steps=int(steps if steps is not None else t["steps"][mode]), batch_size=int(t["batch_size"]),
                       lr=lr_for(cfg, kind), eval_every=int(t["eval_every"][mode]), patience=int(t["patience"]),
                       weight_decay=float(t["weight_decay"]), warmup_frac=float(t["warmup_frac"]),
                       grad_clip=float(t["grad_clip"]), seed=int(cfg["seed"]),
                       precision=str(t.get("precision", "fp32")), **over)


def prepare_data(adapter, frame, manifest, plan, prot, seed):
    """The window sampler over the training rows and the fixed validation windows."""
    from ch03_zeroshot.data import context_cap

    arrays, names = adapter.training_arrays(frame, plan, prot)
    context = min(prot.train_context, getattr(adapter, "train_context", None) or prot.train_context)
    sampler = WindowSampler(arrays, context=context, target=adapter.target_length(prot),
                            min_past=min(prot.min_past, max(1, prot.n_train - adapter.target_length(prot))),
                            seed=seed, names=names)
    varrays, vnames = adapter.validation_arrays(frame, plan, prot)
    val = validation_windows(varrays, prot.val_rows, context_cap(plan, adapter.zs.max_context), names=vnames)
    return sampler, val


def fine_tune(adapter, frame, manifest, plan, prot, cfg, strategy: str, mode: str = "full", steps=None, log=print,
              data=None, keep_start: bool = True):
    """Apply ``strategy`` to a fresh copy of the pretrained network and train it. Returns (network, record).

    The adapter's own network is left untouched; the caller installs the returned one for forecasting.
    keep_start=False: the best trained step is returned even if the zero-shot start was better (Notebook 14).
    """
    own = {} if keep_start else {"keep_start": False}
    spec = dict(cfg["strategies"][strategy])
    kind = spec["kind"]
    if getattr(adapter, "train_batch_size", None):        # a large model trains with a smaller batch
        cfg = {**cfg, "trainer": {**cfg["trainer"], "batch_size": int(adapter.train_batch_size)}}
    if getattr(adapter, "learning_rates", None):          # a model whose recipe uses other learning rates
        cfg = {**cfg, "trainer": {**cfg["trainer"], "lr": {**cfg["trainer"]["lr"], **adapter.learning_rates}}}
    seed_everything(int(cfg["seed"]))
    base = adapter.network()
    net = adapter.clone(base) if hasattr(adapter, "clone") else copy.deepcopy(base)
    sampler, val = data if data is not None else prepare_data(adapter, frame, manifest, plan, prot, int(cfg["seed"]))
    record = {"strategy": strategy, "spec": spec, "parameters": count(net)}
    if kind == "none":
        for p in net.parameters():
            p.requires_grad_(False)
        res = train(adapter, net, sampler, val, train_config(cfg, kind, mode, steps=0), log=None)
        record.update(parameters=count(net), train=res.as_dict())
        return net, record
    anchor = None
    if kind == "lpft":
        total = int(steps if steps is not None else cfg["trainer"]["steps"][mode])
        n_head = max(1, int(round(float(spec.get("head_share", 0.3)) * total)))
        head_only(net, adapter.family)
        log(f"  LP-FT phase 1: head only, {n_head} steps")
        r1 = train(adapter, net, sampler, val, train_config(cfg, "head", mode, steps=n_head, **own), log=log)
        net, rep = apply_strategy(net, {"kind": "full"}, adapter.family)
        log(f"  LP-FT phase 2: all weights, {total - n_head} steps")
        r2 = train(adapter, net, sampler, val, train_config(cfg, "full", mode, steps=total - n_head, **own), log=log)
        for p in net.parameters():
            p.requires_grad_(False)
        # one record for both phases: steps of phase 2 continue after phase 1
        curve = r1.curve + [{**c, "step": c["step"] + r1.steps_run} for c in r2.curve[1:]]
        best_step = r1.steps_run + r2.best_step if r2.improved else r1.best_step
        merged = {**r2.as_dict(), "val_loss_zero_shot": r1.val_loss_zero_shot, "best_step": best_step,
                  "steps_run": r1.steps_run + r2.steps_run, "seconds": round(r1.seconds + r2.seconds, 1),
                  "peak_mem_mb": max(x for x in (r1.peak_mem_mb, r2.peak_mem_mb, 0) if x is not None),
                  "curve": curve}
        record.update(parameters=rep, train=merged, phases={"head": r1.as_dict(), "all": r2.as_dict()},
                      learning_rate={"head": lr_for(cfg, "head"), "all": lr_for(cfg, "full")})
        return net, record
    net, rep = apply_strategy(net, spec, adapter.family)
    if hasattr(adapter, "prepare_training"):
        adapter.prepare_training(net)
    if spec.get("l2sp"):
        anchor = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}
    log(f"  {strategy}: {rep['trainable']:,} of {rep['total']:,} parameters train ({rep['share_percent']}%)")
    res = train(adapter, net, sampler, val, train_config(cfg, kind, mode, steps=steps, l2sp=float(spec.get("l2sp", 0)),
                                                         **own), anchor=anchor, log=log)
    if kind == "lora":
        net = merge_lora(net)
    for p in net.parameters():
        p.requires_grad_(False)
    record.update(parameters=rep, train=res.as_dict(), learning_rate=lr_for(cfg, kind))
    return net, record


def forecast_rows(adapter, frame, manifest, plan, model_label, dataset):
    """Forecast every split row with the adapter's current network; long layout with quantile columns."""
    from ch03_zeroshot.data import YEAR_STEPS, build_inputs, context_cap

    adapter.zs.set_season_length(YEAR_STEPS[dataset])
    cap = context_cap(plan, adapter.zs.max_context)
    parts, seconds = [], 0.0
    for h, rows in manifest.groupby("horizon"):
        inputs, keys, tests = build_inputs(frame, rows, plan, cap)
        t0 = time.perf_counter()
        outs = adapter.zs.predict(inputs, int(h), taus=TAUS)
        seconds += time.perf_counter() - t0
        for out, (g, hh, r, origin), test in zip(outs, keys, tests):
            mean = np.atleast_2d(np.asarray(out.mean, float))
            q = None if out.quantiles is None else np.asarray(out.quantiles, float)
            if q is not None and q.ndim == 2:
                q = q[:, None, :]                       # (Q, 1, H)
            for j, name in enumerate(g):
                d = {"dataset": dataset, "model": model_label, "series": name, "horizon": int(hh), "window": int(r),
                     "step": np.arange(1, int(hh) + 1), "ds": test.index, "y_true": test[name].to_numpy(float),
                     "y_pred": mean[j][:int(hh)]}
                if q is not None:
                    for k, c in enumerate(QCOLS):
                        d[c] = q[k, j, :int(hh)]
                parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True), seconds


_ZS_VALIDATION = {}        # (model key, dataset) -> validation WQL of the pretrained model, computed once


def validation_wql(adapter, frame, plan, prot, dataset) -> float:
    """Score of the adapter's current model on the validation windows (all before the cut), comparable across
    models: the weighted quantile loss when the model forecasts quantiles, otherwise the absolute error relative to
    the actual values (sum |e| / sum |y|). Used to compare runs and to guard the native fine-tuning routes."""
    from .probabilistic import TAUS as T, pinball

    val, _ = forecast_rows(adapter, frame, prot.val_rows, plan, "validation", dataset)
    quantiles = set(QCOLS) <= set(val.columns) and not val[QCOLS].isna().all().all()
    scores = []
    for _, g in val.groupby(["series", "window"]):
        y = g["y_true"].to_numpy(float)
        if quantiles:
            Q = g[QCOLS].to_numpy(float).T
            scores.append(2 * sum(pinball(y, Q[k], t).sum() for k, t in enumerate(T)) / (len(T) * np.abs(y).sum()))
        else:
            scores.append(np.abs(y - g["y_pred"].to_numpy(float)).sum() / np.abs(y).sum())
    return float(np.mean(scores))


def versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "peft", "chronos", "numpy", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:   # noqa: BLE001 - a missing package is simply not listed
            pass
    return out



def _no_step_kept(record: dict) -> bool:
    """True when no training step beat the zero-shot model: the chosen step is 0 (and 0 in every branch, for
    models such as TTM that train one network per forecast length)."""
    t = record.get("train", {})
    return t.get("best_step", 1) == 0 and all(b.get("best_step", 1) == 0 for b in (t.get("branches") or {}).values())


def run(key: str, strategy: str, dataset: str, roots, cfg: dict, mode: str = "quick", adapter=None, device=None,
        steps=None, max_train_rows="config", tag: str | None = None, log=print, keep_start: bool = True) -> dict:
    """Fine-tune ``key`` with ``strategy`` on ``dataset`` and forecast its test windows; returns the run record.

    mode: "quick" (few steps, two shortest horizons, fixed origin; written to *_smoke folders) or "full".
    tag: suffix for the stored name (the data-budget runs use it); the name is <key>__<strategy>[_<tag>].
    keep_start=False (Notebook 14): no zero-shot fallback, the method's own best trained step is forecast; the run
    is stored apart, in results/runs_own/ and results/forecasts_own/, so no notebook ever deploys it.
    """
    from ch03_zeroshot.data import input_plan, load_frame, load_manifest

    set_threads()
    root3, root4 = Path(roots.ch3), Path(roots.ch4)
    frame, manifest = load_frame(root3, dataset), load_manifest(root3, dataset)
    prot = make_protocol(frame, manifest, cfg, max_train_rows=max_train_rows)
    assert_no_leakage(prot, frame, manifest)
    if adapter is None:
        adapter = get_adapter(key, device=device).load()
    plan = input_plan(root3, dataset, adapter.capabilities())
    if hasattr(adapter, "prepare"):        # adapters whose network depends on the dataset's channels (Notebook 11b, 11c)
        adapter.prepare(plan)
    if not keep_start:
        if getattr(adapter, "native", False):
            raise ValueError("keep_start=False needs the chapter's own training loop (not a library's fit)")
        tag = tag or "own"
    name = label(key, strategy) + (f"_{tag}" if tag else "")
    log(f"{adapter.name} | {strategy} | {dataset}: training rows {frame.index[prot.train_lo].date()} to "
        f"{frame.index[prot.train_hi - 1].date()}, validation to {frame.index[prot.cut - 1].date()}, "
        f"device {adapter.device}")
    if steps is None and mode == "full" and getattr(adapter, "full_steps", None):
        steps = int(adapter.full_steps)    # a large model's full run is capped (its adapter says why)
    native = getattr(adapter, "native", False)
    base = adapter.state() if native else adapter.network()
    install = adapter.install if native else adapter.set_network
    zs_key = (adapter.key, dataset, mode)
    if zs_key not in _ZS_VALIDATION:
        seed_everything(int(cfg["seed"]))  # sampling models (Moirai, Lag-Llama, Toto) draw the same paths each run
        _ZS_VALIDATION[zs_key] = (validation_wql(adapter, frame, plan, prot, dataset)
                                  if getattr(adapter, "has_zero_shot", True) else float("nan"))
    v0 = _ZS_VALIDATION[zs_key]
    if native and strategy != "zero_shot":
        trained, record = adapter.native_fit(frame, manifest, plan, prot, cfg, strategy, mode=mode, steps=steps,
                                             log=log)
    elif native:
        trained, record = base, {"strategy": strategy, "spec": dict(cfg["strategies"][strategy]),
                                 "parameters": {**count(adapter.network()), "trainable": 0, "share_percent": 0.0},
                                 "train": {"steps_run": 0, "best_step": 0, "seconds": 0.0, "curve": []}}
    else:
        trained, record = fine_tune(adapter, frame, manifest, plan, prot, cfg, strategy, mode=mode, steps=steps,
                                    log=log, keep_start=keep_start)
    install(trained)
    try:
        seed_everything(int(cfg["seed"]))
        v1 = validation_wql(adapter, frame, plan, prot, dataset)
        record["validation_wql"] = {"zero_shot": v0, "fine_tuned": v1}
        if native and getattr(adapter, "guard", True) and strategy != "zero_shot" and not v1 < v0:
            # the library's fit has no step-0 check, so we add it: keep the pretrained model if the fine-tuned
            # one is not better on the validation windows (the same rule our own trainer applies)
            install(base)
            record["kept"] = "zero-shot weights: the fine-tuned model did not lower the validation WQL"
            log(f"  validation WQL {v0:.4f} -> {v1:.4f}: not better, the zero-shot model is kept")
        elif not keep_start and strategy != "zero_shot":
            record["kept"] = "the method's own weights: best trained step, no zero-shot fallback (illustration)"
        elif strategy == "zero_shot" or (getattr(adapter, "has_zero_shot", True) and _no_step_kept(record)):
            record["kept"] = ("zero-shot weights" if strategy == "zero_shot" else
                              "zero-shot weights: no training step lowered the validation loss")
        else:
            record["kept"] = "fine-tuned weights"
        rows = manifest
        if mode == "quick":
            rows = manifest[manifest["primary"] & manifest["horizon"].isin(sorted(manifest["horizon"].unique())[:2])]
        seed_everything(int(cfg["seed"]))
        df, fc_seconds = forecast_rows(adapter, frame, rows, plan, name, dataset)
    finally:
        install(base)                      # the adapter goes back to the pretrained model
    own = "" if keep_start else "_own"
    sub = f"forecasts{own}_smoke" if mode == "quick" else f"forecasts{own}"
    out = root4 / "results" / sub / dataset / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    record.update(model=key, name=adapter.name, checkpoint=adapter.zs.checkpoint, dataset=dataset, label=name,
                  mode=mode, device=adapter.device, protocol=prot.summary(frame),
                  covariates={"known_future": plan["known_future"], "past_only": plan["past_only"]},
                  forecast_seconds=round(fc_seconds, 1), n_forecast_rows=len(df),
                  nan_forecasts=int(df["y_pred"].isna().sum()), versions=versions(),
                  finished_utc=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"))
    runs = root4 / "results" / (f"runs{own}_smoke" if mode == "quick" else f"runs{own}") / dataset
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{name}.json").write_text(json.dumps(record, indent=1, default=str))
    from .tracking import log_run

    log_run(record, cfg)
    return record


def bias_correct(key: str, dataset: str, roots, cfg: dict, mode: str = "quick", adapter=None, device=None,
                 log=print) -> dict:
    """Zero-shot plus bias correction (plan strategy S1c), the cheapest adaptation there is.

    The pretrained model forecasts the validation windows (all before the cut); each series' mean error over them,
    b = mean(actual - forecast), is added to every test forecast (point and quantiles) of the zero-shot run. Nothing
    trains. Writes results/forecasts[_smoke]/<dataset>/<key>__bias_corrected.csv and its run record.
    """
    from ch03_zeroshot.data import input_plan, load_frame, load_manifest

    set_threads()
    root3, root4 = Path(roots.ch3), Path(roots.ch4)
    frame, manifest = load_frame(root3, dataset), load_manifest(root3, dataset)
    prot = make_protocol(frame, manifest, cfg)
    assert_no_leakage(prot, frame, manifest)
    if adapter is None:
        adapter = get_adapter(key, device=device).load()
    plan = input_plan(root3, dataset, adapter.capabilities())
    val, _ = forecast_rows(adapter, frame, prot.val_rows, plan, "validation", dataset)
    err = val["y_true"] - val["y_pred"]
    bias = err.groupby(val["series"]).mean()
    sub = "forecasts_smoke" if mode == "quick" else "forecasts"
    zs = root4 / "results" / sub / dataset / f"{label(key, 'zero_shot')}.csv"
    if zs.exists():
        df = pd.read_csv(zs, parse_dates=["ds"])
    else:
        rows = manifest
        if mode == "quick":
            rows = manifest[manifest["primary"] & manifest["horizon"].isin(sorted(manifest["horizon"].unique())[:2])]
        df, _ = forecast_rows(adapter, frame, rows, plan, label(key, "zero_shot"), dataset)
    name = label(key, "bias_corrected")
    df["model"] = name
    shift = df["series"].map(bias).fillna(0.0)
    for c in ["y_pred", *[q for q in QCOLS if q in df.columns]]:
        df[c] = df[c] + shift
    out = root4 / "results" / sub / dataset / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    record = {"strategy": "bias_corrected", "model": key, "name": adapter.name, "dataset": dataset, "label": name,
              "mode": mode, "bias_per_series": {k: round(float(v), 6) for k, v in bias.items()},
              "validation_windows": int(len(prot.val_rows)), "protocol": prot.summary(frame),
              "parameters": {"trainable": 0}, "train": {}, "versions": versions(),
              "finished_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    runs = root4 / "results" / ("runs_smoke" if mode == "quick" else "runs") / dataset
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{name}.json").write_text(json.dumps(record, indent=1, default=str))
    log(f"{adapter.name} | bias correction | {dataset}: " +
        ", ".join(f"{k} {v:+.3f}" for k, v in bias.items()))
    return record


def context_adapt(key: str, dataset: str, roots, cfg: dict, mode: str = "full", adapter=None, device=None,
                  log=print) -> dict:
    """Context adaptation (plan strategy S1a): nothing trains; the context length is chosen on the validation windows.

    For every length in ``context_grid`` the pretrained model forecasts the validation windows and its validation
    score (WQL) is recorded; the length with the lowest score forecasts the test windows. The test forecasts of
    every length are kept in results/forecasts_context/ for the notebook's sensitivity plot (they never choose).
    """
    from ch03_zeroshot.data import context_cap, input_plan, load_frame, load_manifest

    set_threads()
    root3, root4 = Path(roots.ch3), Path(roots.ch4)
    frame, manifest = load_frame(root3, dataset), load_manifest(root3, dataset)
    prot = make_protocol(frame, manifest, cfg)
    assert_no_leakage(prot, frame, manifest)
    adapter = adapter or get_adapter(key, device=device).load()
    plan = input_plan(root3, dataset, adapter.capabilities())
    grid = cfg["context_grid"][prot.grain]
    eff = context_cap(plan, adapter.zs.max_context)   # the context Chapter 3 gave the model (daily: 2,048 rows)
    default = f"{eff} steps" if eff and eff < len(frame) else "all rows"
    old = adapter.zs.max_context
    rows, sub = [], "_smoke" if mode == "quick" else ""
    try:
        for L in grid:
            adapter.zs.max_context = int(L)
            seed_everything(int(cfg["seed"]))
            v = validation_wql(adapter, frame, plan, prot, dataset)
            tag = f"{key}__context_{L}"
            df, _ = forecast_rows(adapter, frame, manifest, plan, tag, dataset)
            out = root4 / "results" / f"forecasts_context{sub}" / dataset / f"{tag}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            rows.append({"context": int(L), "validation_score": v, "label": tag})
            log(f"  context {L}: validation score {v:.4f}")
        best = min(rows, key=lambda r: r["validation_score"])
        v0 = next((r["validation_score"] for r in rows if r["context"] == old), None)
        if v0 is None:                    # the default length is not on the grid: score it too, for the record
            adapter.zs.max_context = old
            seed_everything(int(cfg["seed"]))
            v0 = validation_wql(adapter, frame, plan, prot, dataset)
        adapter.zs.max_context = best["context"]
        name = label(key, "context_adapted")
        seed_everything(int(cfg["seed"]))
        df, _ = forecast_rows(adapter, frame, manifest, plan, name, dataset)
    finally:
        adapter.zs.max_context = old
    out = root4 / "results" / f"forecasts{sub}" / dataset / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    record = {"strategy": "context_adapted", "model": key, "name": adapter.name, "dataset": dataset, "label": name,
              "mode": mode, "grid": rows, "chosen_context": best["context"], "default_context": default,
              "model_max_context": old, "validation_wql": {"zero_shot": v0, "fine_tuned": best["validation_score"]},
              "kept": f"context of {best['context']} steps, chosen on the validation windows (Chapter 3: {default})",
              "parameters": {"trainable": 0}, "train": {}, "protocol": prot.summary(frame), "versions": versions(),
              "finished_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    runs = root4 / "results" / f"runs{sub}" / dataset
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{name}.json").write_text(json.dumps(record, indent=1, default=str))
    log(f"{adapter.name} | context adaptation | {dataset}: chose {best['context']} (Chapter 3: {default})")
    return record
