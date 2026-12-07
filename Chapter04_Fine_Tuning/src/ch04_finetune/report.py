# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Figures and tables of the Chapter 4 notebooks. Plots of forecasts against actual values reuse Chapter 3's
``ch03_zeroshot.report`` so both chapters' figures look the same."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .probabilistic import score_quantiles

BLOCK_COLORS = {"training": "#2a78d6", "validation": "#eda100", "test": "#e34948"}


# --------------------------------------------------------------------------- loading
def load_runs(root4, datasets=None, smoke=False, sub="runs") -> dict:
    """{(dataset, label): run record} from results/<sub>[_smoke]/<dataset>/<label>.json (sub: "runs", or
    "runs_own" for Notebook 14's runs without the zero-shot fallback)."""
    base = Path(root4) / "results" / (sub + ("_smoke" if smoke else ""))
    out = {}
    for d in sorted(base.iterdir()) if base.exists() else []:
        if datasets is not None and d.name not in datasets:
            continue
        for f in sorted(d.glob("*.json")):
            out[(d.name, f.stem)] = json.loads(f.read_text())
    return out


def load_forecasts(root4, labels=None, datasets=None, smoke=False, sub="forecasts") -> pd.DataFrame:
    """Chapter 4's stored forecasts (same layout as Chapter 3's, plus quantile columns); sub: the results folder
    ("forecasts", or "forecasts_own", "forecasts_wise", ...)."""
    from ch03_zeroshot.report import load_forecasts as load3

    if sub == "forecasts":
        return load3(root4, models=labels, datasets=datasets, smoke=smoke)
    base = Path(root4) / "results" / (sub + ("_smoke" if smoke else ""))
    parts = [pd.read_csv(f, parse_dates=["ds"]) for d in (sorted(base.iterdir()) if base.exists() else [])
             if datasets is None or d.name in datasets for f in sorted(d.glob("*.csv"))
             if (labels is None or f.stem in labels) and f.stat().st_size > 1]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run_table(runs: dict) -> pd.DataFrame:
    """One row per run: what trained, how long, and what the validation windows said."""
    rows = []
    for (ds, lab), r in runs.items():
        if not r.get("train"):            # context adaptation and bias correction train nothing
            continue
        t = r.get("train", {})
        p = r.get("parameters", {})
        v0, vb = t.get("val_loss_zero_shot"), t.get("best_val_loss")
        tl = [c["train_loss"] for c in t.get("curve") or [] if c.get("train_loss") is not None]
        rows.append({"dataset": ds, "run": lab, "strategy": r.get("strategy"),
                     "trainable parameters": p.get("trainable"), "share %": p.get("share_percent"),
                     "steps run": t.get("steps_run"), "chosen step": t.get("best_step"),
                     "validation loss, zero-shot": None if v0 is None else round(v0, 4),
                     "validation loss, chosen": None if vb is None else round(vb, 4),
                     "validation change %": None if not v0 else round(100 * (vb - v0) / abs(v0), 2),
                     # mean training loss over the steps before the first and the last evaluation
                     "training loss, first": tl[0] if tl else None, "training loss, last": tl[-1] if tl else None,
                     "training seconds": t.get("seconds"), "peak memory MB": t.get("peak_mem_mb"),
                     "device": r.get("device"), "precision": t.get("amp")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- scoring
def score(forecasts: pd.DataFrame, root3) -> pd.DataFrame:
    """Chapter 3's 14 point metrics, plus WQL, 80% coverage and MSIS where quantiles are stored."""
    from ch03_zeroshot.metrics import SCALE_LAG, evaluate, histories

    pts = pd.concat([evaluate(g, root3, ds) for ds, g in forecasts.groupby("dataset")], ignore_index=True)
    hist = {}
    for ds in forecasts["dataset"].unique():
        hist.update({(ds, *k): v for k, v in histories(root3, ds).items()})
    prob = score_quantiles(forecasts, hist, lambda d: SCALE_LAG[d])
    if prob.empty:
        return pts
    return pts.merge(prob, on=["dataset", "model", "series", "horizon", "window"], how="left")


def summary(scores: pd.DataFrame, metrics=("MASE", "RMSSE", "MAE", "RMSE", "ME", "BIAS", "WQL", "coverage_80", "MSIS"),
            by=("dataset", "model")) -> pd.DataFrame:
    """Mean of each metric as Chapter 3 reports it: first over the rolling windows of each (dataset, series,
    horizon), then over the cells in ``by`` (uniform averaging, so a horizon with fewer windows weighs the same)."""
    from ch03_zeroshot.metrics import aggregate

    agg = aggregate(scores)
    cols = [m for m in metrics if m in agg.columns]
    return agg.groupby(list(by))[cols].mean().reset_index()


def show(df, digits=3, caption=None, fmt=None):
    """Display a table with a dash, never NaN, in an empty cell; ``fmt`` maps columns to their own format."""
    from IPython.display import display

    sty = df.style.format(precision=digits, na_rep="–", thousands=",")
    if fmt:
        cols = [c for c in fmt if c in df.columns]
        sty = sty.format({c: fmt[c] for c in cols}, subset=cols, na_rep="–")
    if caption:
        sty = sty.set_caption(caption)
    display(sty)


# --------------------------------------------------------------------------- figures
def plot_timeline(frames: dict, protocols: dict, manifests: dict, path=None):
    """Figure 4.0a: training rows, validation windows and the test windows of every dataset on one time axis."""
    import matplotlib.pyplot as plt

    names = list(frames)
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 0.95 * len(names) + 0.8), squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        f, p, m = frames[name], protocols[name], manifests[name]
        idx = f.index
        ax.barh(0, idx[p.train_hi - 1] - idx[p.train_lo], left=idx[p.train_lo], height=0.5,
                color=BLOCK_COLORS["training"], label="training rows")
        if p.train_lo > 0:
            ax.barh(0, idx[p.train_lo] - idx[0], left=idx[0], height=0.5, color="#d8d7d2", label="older rows (not used)")
        ax.barh(0, idx[p.cut - 1] - idx[p.val_start], left=idx[p.val_start], height=0.5,
                color=BLOCK_COLORS["validation"], label="validation windows")
        ax.barh(0, pd.Timestamp(m["test_end"].max()) - pd.Timestamp(m["test_start"].min()),
                left=pd.Timestamp(m["test_start"].min()), height=0.5, color=BLOCK_COLORS["test"],
                label="test windows (Chapter 3)")
        ax.axvline(idx[p.cut], color="#0b0b0b", lw=0.8, ls="--")
        ax.set_yticks([0])
        ax.set_yticklabels([name])
        ax.set_ylim(-0.6, 0.6)
        ax.grid(axis="y", visible=False)
        ax.text(idx[p.cut], 0.42, f" cut {idx[p.cut].date()}", fontsize=7.5, va="bottom")
    handles, labels = {}, []
    for ax in axes[:, 0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Figure 4.0a · What each dataset gives to training, validation and testing", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    if path:
        fig.savefig(Path(path).with_suffix(".png"), dpi=200)
        fig.savefig(Path(path).with_suffix(".pdf"))
    return fig


def plot_curves(runs: dict, labels=None, title="", path=None):
    """Validation loss against training steps for each run; a marker shows the step that was kept."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for (ds, lab), r in runs.items():
        if labels is not None and lab not in labels:
            continue
        c = pd.DataFrame(r["train"]["curve"])
        if len(c) < 2:
            continue
        line, = ax.plot(c["step"], c["val_loss"], marker="o", ms=2.5, lw=1.2, label=f"{lab} ({ds})")
        b = r["train"]["best_step"]
        ax.plot([b], c.loc[c["step"] == b, "val_loss"], marker="*", ms=11, color=line.get_color())
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss")
    ax.set_title(title or "Validation loss during fine-tuning (star: the weights that were kept)", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    if path:
        fig.savefig(Path(path).with_suffix(".png"), dpi=200)
        fig.savefig(Path(path).with_suffix(".pdf"))
    return fig


def bias_table(scores: pd.DataFrame, models, by=("dataset", "horizon")) -> pd.DataFrame:
    """Mean error (actual minus forecast) and the bias ratio ME/MAE by horizon: positive = forecasts too low."""
    d = scores[scores["model"].isin(models)]
    t = d.groupby([*by, "model"])[["ME", "BIAS"]].mean().unstack("model")
    return t


def forecast_value_added(agg: pd.DataFrame, reference: str, metric="MASE") -> pd.Series:
    """100 * (1 - metric / metric of the reference) per model: positive = better than the reference."""
    ref = float(agg.loc[agg["model"] == reference, metric].mean())
    return (100 * (1 - agg.groupby("model")[metric].mean() / ref)).round(2)


def paired_dm(forecasts: pd.DataFrame, a: str, b: str, power=1) -> pd.DataFrame:
    """Diebold-Mariano-HLN test of models a and b per (dataset, horizon), on the errors of every step of every
    window and series, window after window. The steps of one forecast share its errors, so the variance keeps
    autocovariances up to lag H - 1 with Bartlett weights. Statistic < 0 means a has the smaller loss."""
    from .compare import dm_test

    rows = []
    keys = ["dataset", "series", "horizon", "window", "step"]
    fa = forecasts[forecasts["model"] == a].set_index(keys)
    fb = forecasts[forecasts["model"] == b].set_index(keys)
    common = fa.index.intersection(fb.index)
    fa, fb = fa.loc[common].sort_index(), fb.loc[common].sort_index()
    for (ds, h), ga in fa.groupby(level=["dataset", "horizon"]):
        gb = fb.loc[ga.index]
        ea, eb = (ga["y_true"] - ga["y_pred"]).to_numpy(), (gb["y_true"] - gb["y_pred"]).to_numpy()
        stat, p = dm_test(ea, eb, h=int(h), power=power, kernel="bartlett")
        rows.append({"dataset": ds, "horizon": int(h), "errors": len(ea), "DM-HLN": stat, "p-value": p,
                     "verdict": "-" if np.isnan(p) else (f"{a} better" if p < 0.05 and stat < 0 else
                                                         (f"{b} better" if p < 0.05 else "no significant difference"))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- names and cached scores
STRATEGY_NAMES = {"zero_shot": "zero-shot", "head": "head only", "last2": "last 2 blocks", "bitfit": "BitFit",
                  "lora": "LoRA", "dora": "DoRA", "full": "full fine-tune", "full_l2sp": "full + L2-SP",
                  "lpft": "LP-FT", "bias_corrected": "zero-shot + bias correction",
                  "context_adapted": "zero-shot, context chosen on validation", "context": "zero-shot, context",
                  "wise_ft": "WiSE-FT", "wise": "WiSE-FT", "full_replay": "full + replay", "global": "global fine-tune",
                  "residual_ridge": "zero-shot + ridge covariate adapter",
                  "residual_intercept": "zero-shot + per-step bias adapter",
                  "residual_lgbm": "zero-shot + LightGBM covariate adapter",
                  "zs_ft": "Chronos-Bolt zero-shot and fine-tuned, mean", "deployed_median": "deployed runs, median",
                  "deployed_weighted": "deployed runs, validation-weighted mean",
                  "zero_shot_median": "zero-shot runs, median", "new_layers": "new mixing layers only"}


EXTRA_NAMES = {"moment": "MOMENT-1 (small)", "ensemble": "Ensemble",     # models that Chapter 3 did not run
               "ttm_exog": "TTM-r2 + covariates", "moirai11_cov": "Moirai-1.1 + covariates"}   # Notebooks 11b, 11c


def _tag(tag: str) -> str:
    """Readable form of a run tag: last2y -> last 2 years, lr3e-5 -> learning rate 3e-5, r4 -> rank 4, ..."""
    import re

    if tag.startswith("from_"):
        return f"trained on {tag[5:]}"
    m = re.fullmatch(r"last(\d+)y", tag)
    if m:
        return f"last {m.group(1)} year" + ("s" if m.group(1) != "1" else "")
    if tag.startswith("lr"):
        return f"learning rate {tag[2:]}"
    m = re.fullmatch(r"r(\d+)", tag)
    if m:
        return f"rank {m.group(1)}"
    m = re.fullmatch(r"a(\d{3})", tag)
    if m:
        return f"alpha {int(m.group(1)) / 100:.2f}"
    if tag == "own":
        return "own weights, no zero-shot fallback"
    return tag


def display_name(label: str, names3: dict | None = None) -> str:
    """'chronos-bolt__full' -> 'Chronos-Bolt · full fine-tune'; Chapter 3 keys keep Chapter 3's names."""
    if names3 is None:
        from ch03_zeroshot.tables import display_names

        names3 = display_names()
    names3 = {**EXTRA_NAMES, **names3}
    if "__" not in label:
        return names3.get(label, label)
    key, strat = label.split("__", 1)
    for s in sorted(STRATEGY_NAMES, key=len, reverse=True):    # tagged runs, e.g. full_rows1000
        if strat == s or strat.startswith(s + "_"):
            tag = strat[len(s) + 1:]
            return f"{names3.get(key, key)} · {STRATEGY_NAMES[s]}" + (f" ({_tag(tag)})" if tag else "")
    return f"{names3.get(key, key)} · {strat}"


class AutoNames(dict):
    """Display names that fill themselves in: ``names[label]`` and ``names.get(label)`` give the stored name, or
    ``display_name(label)`` for any run label not stored yet."""

    def __init__(self, names3=None, **kw):
        if names3 is None:
            from ch03_zeroshot.tables import display_names

            names3 = display_names()
        super().__init__({**EXTRA_NAMES, **names3}, **kw)
        self._names3 = dict(self)

    def __missing__(self, key):
        return display_name(key, self._names3)

    def get(self, key, default=None):
        return self[key] if key in self or isinstance(key, str) else default


def ch3_scores(root3, models=None, datasets=None) -> pd.DataFrame:
    """Chapter 3's per-forecast metrics, read (never rewritten) from its results/tables/scores_per_forecast.csv."""
    s = pd.read_csv(Path(root3) / "results" / "tables" / "scores_per_forecast.csv")
    if models is not None:
        s = s[s["model"].isin(models)]
    if datasets is not None:
        s = s[s["dataset"].isin(datasets)]
    return s.reset_index(drop=True)


def scores_cached(root3, root4, labels=None, datasets=None, smoke=False, refresh=False, sub="forecasts") -> pd.DataFrame:
    """Per-forecast metrics of Chapter 4's stored runs (point metrics plus WQL, coverage and MSIS), cached in
    results/tables/scores_per_forecast[_smoke].csv. Each cached row carries the MD5 checksum of the forecast file
    it was scored from, so a run is scored again only when its file is new or its content changed (file times
    are not used: a fresh clone gives every file the same time).
    sub: the results folder ("forecasts", or "forecasts_wise", "forecasts_cross", "forecasts_context")."""
    import hashlib

    extra = "" if sub == "forecasts" else "_" + sub.replace("forecasts_", "")
    path = Path(root4) / "results" / "tables" / f"scores_per_forecast{extra}{'_smoke' if smoke else ''}.csv"
    base = Path(root4) / "results" / (sub + ("_smoke" if smoke else ""))
    files = [f for d in sorted(base.iterdir()) if base.exists() and (datasets is None or d.name in datasets)
             for f in sorted(d.glob("*.csv")) if labels is None or f.stem in labels] if base.exists() else []
    cached = pd.read_csv(path) if path.exists() and not refresh else pd.DataFrame(columns=["dataset", "model"])
    if "source_md5" not in cached.columns:
        cached["source_md5"] = ""
    stored = dict(zip(zip(cached["dataset"], cached["model"]), cached["source_md5"].fillna("").astype(str)))
    sums = {f: hashlib.md5(f.read_bytes()).hexdigest() for f in files}
    todo = [f for f in files if stored.get((f.parent.name, f.stem)) != sums[f]]
    if todo:
        parts = []
        for f in todo:
            fc = pd.read_csv(f, parse_dates=["ds"])
            parts.append(fc.assign(source_md5=sums[f]))
        fc = pd.concat(parts, ignore_index=True)
        md5 = fc.groupby(["dataset", "model"])["source_md5"].first()
        new = score(fc.drop(columns="source_md5"), root3)
        new["source_md5"] = [md5.get((d, m), "") for d, m in zip(new["dataset"], new["model"])]
        drop = set(map(tuple, new[["dataset", "model"]].drop_duplicates().to_numpy()))
        keep = [tuple(x) not in drop for x in cached[["dataset", "model"]].to_numpy()]
        cached = pd.concat([cached[keep], new], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        cached.to_csv(path, index=False)
    out = cached.drop(columns="source_md5")
    if labels is not None:
        out = out[out["model"].isin(labels)]
    if datasets is not None:
        out = out[out["dataset"].isin(datasets)]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- notebook tables
def horizon_table(scores: pd.DataFrame, dataset: str, labels, names=None, metrics=("MASE", "RMSE")) -> pd.DataFrame:
    """Rows: horizons and their mean; columns: metric · model, in the order of ``labels``."""
    names = names or {}
    d = scores[(scores["dataset"] == dataset) & scores["model"].isin(labels)]
    t = summary(d, metrics=metrics, by=("horizon", "model")).pivot(index="horizon", columns="model")
    t.loc["mean"] = t.mean()
    t = t.reindex(columns=[(m, c) for m in metrics for c in labels if (m, c) in t.columns])
    t.columns = [f"{m} · {names.get(c, c)}" for m, c in t.columns]
    return t


def overview(scores: pd.DataFrame, labels, names=None, reference=None,
             metrics=("MASE", "RMSE", "RMSSE", "ME", "WQL", "coverage_80")) -> pd.DataFrame:
    """One row per (dataset, model): mean of each metric (Chapter 3's averaging) and, when ``reference`` is given,
    the change of MASE and RMSE against it in percent (negative = better than the reference)."""
    names = names or {}
    d = scores[scores["model"].isin(labels)]
    t = summary(d, metrics=metrics, by=("dataset", "model"))
    if reference is not None:
        ref = t[t["model"] == reference].set_index("dataset")
        for m in ("MASE", "RMSE"):
            if m in t.columns:
                t[f"{m} vs {names.get(reference, reference)} %"] = [
                    100 * (r[m] / ref.loc[r["dataset"], m] - 1) if r["dataset"] in ref.index else np.nan
                    for _, r in t.iterrows()]
    t["order"] = t["model"].map({m: i for i, m in enumerate(labels)})
    t = t.sort_values(["dataset", "order"]).drop(columns="order")
    t["model"] = t["model"].map(lambda m: names.get(m, m))
    return t.set_index(["dataset", "model"])


def available(root4, labels, datasets, smoke=False, sub="forecasts", every=True) -> list:
    """The labels of ``labels`` that have stored forecasts for every dataset of ``datasets`` (``every=False``: for
    at least one of them)."""
    base = Path(root4) / "results" / (sub + ("_smoke" if smoke else ""))
    test = all if every else any
    return [l for l in labels if test((base / d / f"{l}.csv").exists() for d in datasets)]


def _network_train(record, network=None) -> dict:
    """The training record of one network of a run: the run's own (its first network) or the named one."""
    t = (record or {}).get("train", {})
    if network is None:
        return t
    return (t.get("branches") or t.get("horizons") or {}).get(str(network), {})


def plot_curves_grid(runs: dict, datasets, labels, names=None, title="", path=None, start_label="zero-shot",
                     network=None):
    """One panel per dataset: validation loss against training steps for every run of ``labels`` (a star marks
    the step whose weights were kept; a dashed line, the loss before training). ``start_label`` names that
    starting point: the zero-shot model, or for a model with no zero-shot forecast (MOMENT), its untrained head.
    ``network`` picks one network of a model that trains one per forecast length (TTM's 96-step branch, a MOMENT
    head); by default the first one is drawn. The legend sits under the panels, so it never hides a curve."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    names = names or {}
    fig, axes = plt.subplots(1, len(datasets), figsize=(max(5.2 * len(datasets), 6.4), 3.4), squeeze=False)
    ncol = 4 if len(datasets) > 1 else 2  # legend columns: a single panel is too narrow for four
    handles = {}
    for ax, ds in zip(axes[0], datasets):
        zero = None
        for lab in labels:
            t = _network_train(runs.get((ds, lab)), network)
            if not t.get("curve"):
                continue
            c = pd.DataFrame(t["curve"]).dropna(subset=["val_loss"])
            if c.empty:
                continue
            if zero is None and c["step"].iloc[0] == 0:
                zero = float(c["val_loss"].iloc[0])
            if len(c) < 2:
                continue
            line, = ax.plot(c["step"], c["val_loss"], marker="o", ms=2.5, lw=1.2, label=names.get(lab, lab))
            handles.setdefault(line.get_label(), line)
            b = t.get("best_step")
            if b is not None and (c["step"] == b).any():
                ax.plot([b], c.loc[c["step"] == b, "val_loss"], marker="*", ms=11, color=line.get_color())
        if zero is not None:
            ax.axhline(zero, color="#777777", lw=0.9, ls="--")
            handles.setdefault("start", Line2D([], [], color="#777777", lw=0.9, ls="--",
                                               label=f"{start_label} (step 0)"))
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("training step")
        ax.set_ylabel("validation loss")
        # ticks on round step counts (multiples of 25, 50, 100...), so they fall on the evaluation steps
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2.5, 5, 10], integer=True))
    handles["kept"] = Line2D([], [], color="#555555", marker="*", ms=9, ls="",
                             label="step kept (lowest validation loss)")
    fig.legend(handles=list(handles.values()), loc="lower center", ncol=min(len(handles), ncol), fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    if title:
        fig.suptitle(title, fontsize=10)
    rows = -(-len(handles) // ncol)
    fig.tight_layout(rect=(0, 0.07 * rows + 0.02, 1, 1))
    if path:
        fig.savefig(Path(path).with_suffix(".png"), dpi=200)
        fig.savefig(Path(path).with_suffix(".pdf"))
        rows = [{"dataset": ds, "run": lab, **c} for (ds, lab), r in runs.items() if lab in labels and ds in datasets
                for c in _network_train(r, network).get("curve", [])]
        pd.DataFrame(rows).to_csv(Path(str(path) + "_source.csv"), index=False)
    return fig


def validation_choice(runs: dict, dataset: str, labels) -> str | None:
    """The run of ``labels`` with the lowest validation score on ``dataset``: the choice the protocol allows."""
    best, lab = np.inf, None
    for l in labels:
        r = runs.get((dataset, l))
        if not r or "validation_wql" not in r:
            continue
        v = r["validation_wql"].get("fine_tuned")
        if v is not None and np.isfinite(v) and v < best:
            best, lab = v, l
    return lab


def validation_table(runs: dict, datasets, labels, names=None) -> pd.DataFrame:
    """Validation score (WQL, or relative absolute error for point models) of each run, and what was kept."""
    names = names or {}
    rows = []
    for ds in datasets:
        for l in labels:
            r = runs.get((ds, l))
            if not r:
                continue
            v = r.get("validation_wql", {})
            rows.append({"dataset": ds, "run": names.get(l, l), "validation score, zero-shot": v.get("zero_shot"),
                         "validation score, this run": v.get("fine_tuned"), "weights used": r.get("kept", "–")})
    return pd.DataFrame(rows).set_index(["dataset", "run"])
