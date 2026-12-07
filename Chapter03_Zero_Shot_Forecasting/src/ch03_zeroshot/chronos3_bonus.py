# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""The Chronos-3 bonus (bonus/chronos3/): run the five Chronos-3 sizes zero-shot on the chapter's datasets, score
them, and place them among the Chapter 3 models.

Chronos-3 was released in December 2026, after the chapter was written, so it stays out of the chapter's own runs:

* everything this module writes goes under ``results/bonus_chronos3/`` (forecasts, run logs, tables, figures);
  Notebooks 05a to 12 and their results never read that folder;
* the Chapter 3 scores it compares against are read, never written, from ``results/tables/scores_per_forecast.csv``;
* the models are not in the chapter's registry (``ch03_zeroshot.models.REGISTRY``) or capability table.

The run follows the chapter exactly: the same splits, horizons, rolling windows and context lengths
(``ch03_zeroshot.data``), the same seed, the same point forecast (the median) and the same metrics
(``ch03_zeroshot.metrics``).
"""
# --- cell: chronos3-bonus ---
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ch03_zeroshot.data import YEAR_STEPS, build_inputs, context_cap, input_plan, load_frame, load_manifest, to_long
from ch03_zeroshot.metrics import evaluate
from ch03_zeroshot.runner import SEED, capabilities, count_parameters, seed_everything

OUT = Path("results") / "bonus_chronos3"

# key: (adapter class in ch03_zeroshot.models.chronos3, name in tables, parameters as Amazon states them)
SIZES = {
    "chronos3-tiny": ("Chronos3Tiny", "Chronos-3 (tiny)", "25M"),
    "chronos3-mini": ("Chronos3Mini", "Chronos-3 (mini)", "46M"),
    "chronos3-small": ("Chronos3", "Chronos-3 (small)", "156M"),
    "chronos3-base": ("Chronos3Base", "Chronos-3 (base)", "473M"),
    "chronos3-large": ("Chronos3Large", "Chronos-3 (large)", "1.5B"),
}
KEYS = list(SIZES)

# "The model has seen no data after this date" (model card, TRAINING_DATA.md, checked 7 Dec 2026)
TRAINING_CUTOFF = pd.Timestamp("2025-01-15")

# Where each dataset comes from, and whether that source is in Chronos-3's list of training sources
# (TRAINING_DATA.md of the checkpoints, 75 sources, checked 7 Dec 2026)
SOURCES = {
    "D1": ("Met Office HadCET v2.1", "not listed"),
    "D2": ("Met Office HadCET v2.1; NOAA CPC daily NAO and AO", "NOAA is listed (covariates only)"),
    "D3": ("World Bank Pink Sheet (LME monthly averages)", "not listed"),
    "D4": ("World Bank Pink Sheet; Dallas Fed (Kilian index), BIS, Cleveland Fed via FRED", "not listed"),
    "B1": ("US Energy Information Administration (EIA) via FRED", "EIA is listed"),
    "B2": ("Federal Reserve H.15 via FRED", "not listed (the Treasury's Fiscal Service is, a different publisher)"),
}


def names():
    """Model key -> name in tables and figures: the chapter's models and the Chronos-3 sizes."""
    from ch03_zeroshot.tables import display_names

    return {**display_names(), **{k: v[1] for k, v in SIZES.items()}}


def get_model(key, device="cpu", **kwargs):
    """A Chronos-3 adapter (``ch03_zeroshot.models.chronos3``) for one of the keys in ``SIZES``."""
    from ch03_zeroshot.models import chronos3

    return getattr(chronos3, SIZES[key][0])(device=device, **kwargs)


def out_dir(root, *parts):
    return Path(root).joinpath(OUT, *parts)


def run_model(key, datasets, root, smoke=False, device="cpu", model=None, verbose=False):
    """Forecast every split of ``datasets`` with Chronos-3 size ``key``; returns the run log.

    The same loop as ``ch03_zeroshot.runner.run_model``, writing to results/bonus_chronos3/forecasts/<dataset>/<key>.csv
    and results/bonus_chronos3/runs/<key>.json. ``smoke=True`` runs only the fixed-origin window of the two shortest
    horizons (a quick check) and writes to forecasts_smoke/ and runs_smoke/.
    """
    root = Path(root)
    model = model or get_model(key, device=device)
    t_load = time.perf_counter()
    model.load()
    from ch03_zeroshot.models.chronos3 import REVISIONS, SETTINGS

    log = {"model": key, "name": model.name, "checkpoint": model.checkpoint,
           "revision": model.kwargs.get("revision", REVISIONS.get(model.checkpoint)),
           "load_seconds": round(time.perf_counter() - t_load, 1), "parameters": count_parameters(model),
           "device": model.device, "settings": dict(SETTINGS), "datasets": {}}
    for name in datasets:
        seed_everything(SEED)
        plan = input_plan(root, name, capabilities(model))
        frame, manifest = load_frame(root, name), load_manifest(root, name)
        model.set_season_length(YEAR_STEPS[name])
        if smoke:
            manifest = manifest[manifest["primary"] & manifest["horizon"].isin(sorted(manifest["horizon"].unique())[:2])]
        cap = context_cap(plan, model.max_context)
        parts, seconds, peak = [], 0.0, 0.0
        for h, rows in manifest.groupby("horizon"):
            inputs, keys, tests = build_inputs(frame, rows, plan, cap)
            t0 = time.perf_counter()
            outs = model.predict(inputs, int(h))
            seconds += time.perf_counter() - t0
            peak = max(peak, max((o.meta.get("peak_mem_mb") or 0) for o in outs))
            parts.append(to_long(key, name, outs, keys, tests))
            if verbose:
                print(f"  {name} H={h:>3}: {len(inputs):>3} inputs, {time.perf_counter() - t0:6.1f} s", flush=True)
        df = pd.concat(parts, ignore_index=True)
        target = out_dir(root, "forecasts_smoke" if smoke else "forecasts", name, f"{key}.csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False)
        log["datasets"][name] = {"covariates_used": plan["covariates_used"], "joint": plan["joint"],
                                 "known_future": plan["known_future"], "past_only": plan["past_only"],
                                 "dropped": plan["dropped"], "status": "ok", "seconds": round(seconds, 1),
                                 "peak_mem_mb": round(peak), "context_cap": cap, "n_forecast_rows": len(df),
                                 "nan_forecasts": int(df["y_pred"].isna().sum())}
    log["total_seconds"] = round(sum(d["seconds"] for d in log["datasets"].values()), 1)
    runs = out_dir(root, "runs_smoke" if smoke else "runs")
    runs.mkdir(parents=True, exist_ok=True)
    previous = runs / f"{key}.json"
    if previous.exists():   # keep the entries of datasets run earlier (D1 to D4 in one notebook, B1 and B2 in the other)
        old = json.loads(previous.read_text())
        old["datasets"].update(log["datasets"])
        log = {**old, **{k: v for k, v in log.items() if k != "datasets"}, "datasets": old["datasets"]}
        log["total_seconds"] = round(sum(d.get("seconds", 0) for d in log["datasets"].values()), 1)
    previous.write_text(json.dumps(log, indent=1, default=str))
    return log


def run_summary(root, keys, smoke=False):
    """One row per (model, dataset): seconds, covariates used, status (the layout of ``runner.run_summary``)."""
    rows = []
    for key in keys:
        p = out_dir(root, "runs_smoke" if smoke else "runs", f"{key}.json")
        if not p.exists():
            continue
        log = json.loads(p.read_text())
        for name, d in log["datasets"].items():
            rows.append({"model": log["name"], "dataset": name, "seconds": d.get("seconds"),
                         "covariates": ", ".join(d.get("known_future", []) + d.get("past_only", [])) or "none",
                         "joint": d.get("joint"), "status": d.get("status")})
    return pd.DataFrame(rows)


def cost_table(root, keys, datasets, smoke=False):
    """Forecasting seconds of each size (rows, smallest first) on each dataset, and their total."""
    runs = run_summary(root, keys, smoke)
    t = runs[runs["dataset"].isin(datasets)].pivot_table(index="model", columns="dataset", values="seconds")
    t = t.loc[[SIZES[k][1] for k in keys if SIZES[k][1] in t.index], [d for d in datasets if d in t.columns]]
    t["total"] = t.sum(axis=1)
    return t.style.format("{:.1f}")


def load_forecasts(root, keys=None, datasets=None, smoke=False):
    """Stored Chronos-3 forecasts (long format, the layout of results/forecasts/)."""
    base = out_dir(root, "forecasts_smoke" if smoke else "forecasts")
    parts = []
    for d in sorted(base.iterdir()) if base.exists() else []:
        if datasets is not None and d.name not in datasets:
            continue
        for f in sorted(d.glob("*.csv")):
            if keys is None or f.stem in keys:
                parts.append(pd.read_csv(f, parse_dates=["ds"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def chapter_forecasts(root, models, datasets):
    """The chapter's stored forecasts of ``models`` (read only), to draw next to Chronos-3."""
    from ch03_zeroshot.report import load_forecasts as chapter_load

    return chapter_load(root, models, datasets)


def chapter_scores(root, datasets):
    """Per-forecast metrics of every Chapter 3 model (Notebooks 05a to 11), read from the chapter's cache."""
    s = pd.read_csv(Path(root) / "results" / "tables" / "scores_per_forecast.csv")
    return s[s["dataset"].isin(datasets)].reset_index(drop=True)


def scores(root, keys, datasets):
    """Per-forecast metrics of the stored Chronos-3 forecasts, computed with the chapter's ``metrics.evaluate``;
    also saved to results/bonus_chronos3/tables/scores_per_forecast.csv."""
    fc = load_forecasts(root, keys, datasets)
    s = pd.concat([evaluate(g, root, name) for name, g in fc.groupby("dataset")], ignore_index=True)
    path = out_dir(root, "tables", "scores_per_forecast.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=s.columns)
    keep = old[~old.set_index(["dataset", "model"]).index.isin(s.set_index(["dataset", "model"]).index)]
    pd.concat([keep, s], ignore_index=True).sort_values(["dataset", "model", "series", "horizon", "window"]).to_csv(
        path, index=False)
    return s


def with_test_dates(root, scores_):
    """Add each forecast's test window (start and end date) from the split manifest."""
    man = pd.read_csv(Path(root) / "data" / "splits" / "split_manifest.csv", parse_dates=["test_start", "test_end"])
    return scores_.merge(man[["dataset", "horizon", "window", "test_start", "test_end"]],
                         on=["dataset", "horizon", "window"], how="left")


def cutoff_table(root, datasets):
    """Per dataset: test windows that start on or before Chronos-3's training cutoff, and whether the data's
    source is among its training sources."""
    man = pd.read_csv(Path(root) / "data" / "splits" / "split_manifest.csv", parse_dates=["test_start"])
    rows = []
    for d in datasets:
        m = man[man["dataset"] == d]
        before = m[m["test_start"] <= TRAINING_CUTOFF]
        rows.append({"dataset": d, "test windows": len(m), "start on or before 15 Jan 2025": len(before),
                     "earliest test start": m["test_start"].min().date(),
                     "affected (horizon, window)": ", ".join(f"({h}, {w})" for h, w in
                                                            before[["horizon", "window"]].itertuples(index=False)) or "none",
                     "source": SOURCES[d][0], "source in Chronos-3's training list": SOURCES[d][1]})
    return pd.DataFrame(rows).set_index("dataset")


def leaderboard(agg, dataset, models, metric="MASE", names_=None, top=10, keep=()):
    """Mean ``metric`` of each model on one dataset (over series, horizons and windows) with its rank: the ``top``
    models and every model in ``keep`` wherever it ranks."""
    names_ = names_ or {}
    d = agg[(agg["dataset"] == dataset) & agg["model"].isin(models)]
    t = d.groupby("model")[metric].mean().sort_values().to_frame(f"mean {metric}")
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    t = t[(t["rank"] <= top) | t.index.isin(keep)]
    t.index = t.index.map(lambda m: names_.get(m, m))
    t.index.name = f"{dataset} ({d['model'].nunique()} models)"
    return t


def size_table(root):
    """The five checkpoints as released: size, layers, width, heads, feed-forward width, context, horizon per pass,
    quantile levels, revision (from the config snapshots in data/model_configs/)."""
    rows = []
    for key, (_, name, params) in SIZES.items():
        snap = json.loads((Path(root) / "data" / "model_configs" / f"{key}.json").read_text())
        cfg, cc = snap["config"], snap["config"]["chronos_config"]
        rows.append({"model": name, "parameters": params, "blocks": cfg["num_layers"], "width": cfg["d_model"],
                     "heads": cfg["num_heads"], "feed-forward width": cfg["d_ff"],
                     "context (steps)": cc["context_length"], "steps per pass": cc["max_output_patches"] * cc["output_patch_size"],
                     "quantile levels": len(cc["quantiles"]), "checkpoint": snap["checkpoint"],
                     "revision": snap["revision"][:7]})
    return pd.DataFrame(rows).set_index("model")


def scorecard(agg, keys, foundation, families, names_=None):
    """Notebook 11's scorecard with the Chronos-3 sizes added: the mean rank of every model over the
    (dataset, series, horizon) cells, each cell's ranks rescaled to 0 (best) ... 100 (worst)."""
    from ch03_zeroshot.tables import average_ranks

    names_ = names_ or {}
    r1 = average_ranks(agg, "MASE", percent=True)
    r2 = average_ranks(agg, "RMSSE", percent=True)
    wins = agg.loc[agg.groupby(["dataset", "series", "horizon"])["MASE"].idxmin(), "model"].value_counts()
    card = pd.DataFrame({"mean rank % (MASE)": r1, "mean rank % (RMSSE)": r2, "wins (MASE)": wins,
                         "cells": agg.groupby("model").size(),
                         "datasets": agg.groupby("model")["dataset"].unique().map(", ".join)}).fillna({"wins (MASE)": 0})
    card["family"] = ["Chronos-3 (bonus)" if m in keys else "foundation model" if m in foundation
                      else families.get(m, "baseline") for m in card.index]
    card = card.sort_values("mean rank % (MASE)")
    card.insert(0, "rank", np.arange(1, len(card) + 1))
    card.index = card.index.map(lambda m: names_.get(m, m))
    return card


AGG_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _pinball(y, q, taus):
    """Mean quantile (pinball) loss of the quantiles ``q`` at levels ``taus`` for the outcome ``y``."""
    u = y - np.asarray(q, float)
    return float(np.mean(np.maximum(np.asarray(taus) * u, (np.asarray(taus) - 1) * u)))


def aggregate_forecasts(model, root, dataset, horizons, how="max"):
    """Forecasts of the ``how`` (sum, max or min) of each target over the next H steps, one row per target and
    rolling window of the given horizons, from two routes:

    * ``head_q*``: Chronos-3's aggregation head (``predict_quantiles(..., aggregation=how)``), which forecasts the
      quantiles of the aggregate directly;
    * ``path_q*``: the same aggregate taken over each quantile path of the ordinary per-step forecast (for the max,
      the largest of the H per-step 10 % quantiles, and so on), which is what a model without such a head offers.

    Both routes use the network's raw forecast: the library switches symmetric averaging, trend differencing and
    context upsampling off for the aggregation head ("trained and evaluated on raw forecasts"), so they are switched
    off for the per-step paths too, and the head is the only difference. ``actual`` is the realised aggregate; the
    test window is used only for it.
    """
    root = Path(root)
    if model._model is None:
        model.load()
    plan = input_plan(root, dataset, capabilities(model))
    frame, manifest = load_frame(root, dataset), load_manifest(root, dataset)
    cap = context_cap(plan, model.max_context)
    rows = []
    for h, rr in manifest[manifest["horizon"].isin(horizons)].groupby("horizon"):
        inputs, keys, tests = build_inputs(frame, rr, plan, cap)
        raw = [model._to_input(s, int(h)) for s in inputs]
        kw = dict(prediction_length=int(h), quantile_levels=list(AGG_LEVELS), cross_learning=False)
        head, _ = model._model.predict_quantiles(raw, aggregation=how, **kw)          # (V, 1, Q) per input
        steps, _ = model._model.predict_quantiles(raw, symmetric_averaging=False, trend_differencing=False,
                                                  context_upsampling=False, **kw)     # (V, H, Q) per input
        for k, t, qa, qs in zip(keys, tests, head, steps):
            series, _, window, origin = k
            truth = getattr(t[series].to_numpy(float), how)(axis=0)                   # (V,)
            qa = qa.float().cpu().numpy()[:, 0, :]                                    # (V, Q)
            qp = getattr(qs.float().cpu().numpy(), how)(axis=1)                       # (V, Q)
            for v, name in enumerate(series):
                rows.append({"dataset": dataset, "series": name, "horizon": int(h), "window": int(window),
                             "origin": pd.Timestamp(origin).date(), "actual": truth[v],
                             **{f"head_q{int(round(100 * t_))}": qa[v, j] for j, t_ in enumerate(AGG_LEVELS)},
                             **{f"path_q{int(round(100 * t_))}": qp[v, j] for j, t_ in enumerate(AGG_LEVELS)}})
    return pd.DataFrame(rows)


def aggregate_scores(df):
    """Per horizon: absolute error of the median, quantile loss over the nine levels, and how often the 10 % to
    90 % interval holds the realised value, for the aggregation head and for the per-step quantile paths."""
    out = []
    cols = [f"q{int(round(100 * t))}" for t in AGG_LEVELS]
    for (d, h), g in df.groupby(["dataset", "horizon"]):
        r = {"dataset": d, "horizon": h, "forecasts": len(g)}
        for route, label in (("head", "aggregation head"), ("path", "per-step paths")):
            q = g[[f"{route}_{c}" for c in cols]].to_numpy(float)
            y = g["actual"].to_numpy(float)
            r[("abs. error of the median", label)] = float(np.mean(np.abs(y - q[:, 4])))
            r[("quantile loss", label)] = float(np.mean([_pinball(yi, qi, AGG_LEVELS) for yi, qi in zip(y, q)]))
            r[("80 % interval holds it", label)] = float(np.mean((q[:, 0] <= y) & (y <= q[:, -1])))
        out.append(r)
    t = pd.DataFrame(out).set_index(["dataset", "horizon", "forecasts"])
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    return t


def cutoff_sensitivity(dated, datasets, models, names_=None):
    """Mean MASE of each model on each dataset over all test windows and over the windows that start after
    Chronos-3's training cutoff only, with its rank among all models in ``dated`` (per-forecast scores with test
    dates, from ``with_test_dates``). The means are taken as in the leaderboards (over windows, then over series and
    horizons), so the first column repeats them; a horizon whose windows all start before the cutoff drops out of
    the second. Rows: ``models``."""
    from ch03_zeroshot.metrics import aggregate

    names_ = names_ or {}
    cols = {}
    for d in datasets:
        s = dated[dated["dataset"] == d]
        after_rows = s[s["test_start"] > TRAINING_CUTOFF]
        n_all = len(s.drop_duplicates(["horizon", "window"]))
        n_after = len(after_rows.drop_duplicates(["horizon", "window"]))
        full = aggregate(s).groupby("model")["MASE"].mean()
        after = aggregate(after_rows).groupby("model")["MASE"].mean()
        cols[(d, f"all {n_all} windows")] = full
        cols[(d, "rank")] = full.rank(method="min").astype("Int64")
        cols[(d, f"the {n_after} after the cutoff")] = after
        cols[(d, "rank ")] = after.rank(method="min").astype("Int64")
    t = pd.DataFrame(cols).loc[[m for m in models if m in set(dated["model"])]]
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    t.index = t.index.map(lambda m: names_.get(m, m))
    mase = [c for c in t.columns if not c[1].startswith("rank")]
    return t.style.format("{:.3f}", subset=mase, na_rep="–").format(na_rep="–", subset=[c for c in t.columns
                                                                                         if c not in mase])


def plot_sizes(agg, datasets, refs=(), names_=None, path=None):
    """Mean MASE of each Chronos-3 size on each dataset against its number of parameters (log axis), with the
    models in ``refs`` as dashed lines; returns the figure and the table behind it."""
    import matplotlib.pyplot as plt

    names_ = names_ or {}
    params = {k: float(p[:-1]) * (1e9 if p.endswith("B") else 1e6) for k, (_, _, p) in SIZES.items()}
    t = agg[agg["dataset"].isin(datasets)].groupby(["model", "dataset"])["MASE"].mean().unstack()[list(datasets)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.3), squeeze=False)
    styles = ["--", ":", "-.", (0, (5, 1))]
    keys = [k for k in KEYS if k in t.index]
    for ax, d in zip(axes[0], datasets):
        ax.plot([params[k] for k in keys], [t.loc[k, d] for k in keys], "o-", color="#d95f02", lw=2,
                label="Chronos-3")
        for (m, ls) in zip(refs, styles):
            if m in t.index and pd.notna(t.loc[m, d]):
                ax.axhline(t.loc[m, d], ls=ls, color="0.35", lw=1.2, label=names_.get(m, m))
        ax.set_xscale("log")
        ax.set_xticks([params[k] for k in keys])
        ax.set_xticklabels([SIZES[k][2] for k in keys], fontsize=8)
        ax.minorticks_off()
        ax.set_title(d)
        ax.set_xlabel("parameters")
    axes[0][0].set_ylabel("mean MASE")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    table = t.loc[[m for m in KEYS + list(refs) if m in t.index]]
    table.index = table.index.map(lambda m: names_.get(m, m))
    return fig, table


def plot_aggregate(df, horizon, unit="", path=None):
    """Each rolling window of one horizon: the realised maximum (or sum, or minimum), the median and 80 % interval
    of the aggregation head, and the same from the per-step quantile paths."""
    import matplotlib.pyplot as plt

    g = df[df["horizon"] == horizon].sort_values("origin").reset_index(drop=True)
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(max(7.5, 0.9 * len(g) + 2), 3.9))
    for off, route, color, label in ((-0.12, "path", "0.55", "per-step paths"),
                                     (0.12, "head", "#d95f02", "aggregation head")):
        lo, med, hi = (g[f"{route}_q{q}"].to_numpy(float) for q in (10, 50, 90))
        ax.errorbar(x + off, med, yerr=[med - lo, hi - med], fmt="o", color=color, capsize=3, lw=1.5,
                    label=f"{label}: median, 80 % interval")
    ax.plot(x, g["actual"], "k_", ms=18, mew=2.5, label="realised", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"window {w}\n{o}" for w, o in zip(g["window"], g["origin"])], fontsize=8)
    ax.set_ylabel(unit)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
