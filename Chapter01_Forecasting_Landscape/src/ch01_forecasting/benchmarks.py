"""Notebook 06: the GIFT-Eval panorama (published scores, re-aggregated) and our own runs on three Monash datasets.

GIFT-Eval: the result files of the book's models are pinned at one commit of the GIFT-Eval repository and ship in
``results/gift_ba660bb/`` with their SHA-256 digests. Each model's score is the geometric mean, over the 97 dataset
configurations, of its ratio to the seasonal naive baseline, as on the GIFT-Eval leaderboard. Nothing is rerun.

Monash: every series is forecast once, from all its values before the last ``horizon`` ones, by four statistical models
and by Chronos-Bolt-Small without any training (zero-shot).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .scores import TAUS, mase, pinball, wql

GIFT_REVISION = "ba660bb5c2a51e4a823b1fce8ac4b413224f4c55"   # 18 December 2026
GIFT_DIR = "results/gift_ba660bb"
# folder in the GIFT-Eval repository, the name used in this book, and the group shown in the panorama table
GIFT_MODELS = [
    ("Seasonal_Naive", "Seasonal naive", "statistical"), ("Naive", "Naive", "statistical"),
    ("Auto_Arima", "AutoARIMA", "statistical"), ("Auto_ETS", "AutoETS", "statistical"),
    ("Auto_Theta", "AutoTheta", "statistical"),
    ("PatchTST", "PatchTST", "deep learning, trained per dataset"),
    ("TFT", "TFT", "deep learning, trained per dataset"), ("TIDE", "TiDE", "deep learning, trained per dataset"),
    ("N-BEATS", "N-BEATS", "deep learning, trained per dataset"),
    ("DeepAR", "DeepAR", "deep learning, trained per dataset"),
    ("Chronos-3 (Small)", "Chronos-3-Small", "foundation model"), ("TimesFM-3", "TimesFM-3", "foundation model"),
    ("Chronos-2", "Chronos-2", "foundation model"), ("TiRex", "TiRex", "foundation model"),
    ("TimesFM-2.5", "TimesFM-2.5", "foundation model"), ("Moirai2", "Moirai-2.0", "foundation model"),
    ("Toto_Open_Base_1.0", "Toto-1.0", "foundation model"), ("TabPFN-TS", "TabPFN-TS", "foundation model"),
    ("sundial_base_128m", "Sundial-Base", "foundation model"), ("Moirai_base", "Moirai-1.1-Base", "foundation model"),
    ("chronos_bolt_small", "Chronos-Bolt-Small", "foundation model"),
    ("Chronos_small", "Chronos-T5-Small", "foundation model"), ("TTM-R2-Pretrained", "TTM-R2", "foundation model"),
    ("Lag-Llama", "Lag-Llama", "foundation model"),
]
GIFT_METRICS = {"MASE": "eval_metrics/MASE[0.5]", "WQL": "eval_metrics/mean_weighted_sum_quantile_loss"}


def _safe(folder: str) -> str:
    return folder.replace(" ", "_").replace("(", "_").replace(")", "_")


def gift_url(folder: str, name: str) -> str:
    return (f"https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/{GIFT_REVISION}/results/"
            f"{quote(folder)}/{name}")


def gift_sources(root, download: bool = False) -> Path:
    """The pinned result files, checked against ``SHA256SUMS``; ``download`` fetches them again from GitHub."""
    folder = Path(root) / GIFT_DIR
    sums = dict(line.split("  ")[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines())
    for model, _, _ in GIFT_MODELS:
        for name in ("all_results.csv", "config.json"):
            path = folder / f"{_safe(model)}_{name}"
            if download:
                with urlopen(gift_url(model, name), timeout=60) as stream:
                    payload = stream.read()
                if hashlib.sha256(payload).hexdigest() != sums[path.name]:
                    raise ValueError(f"{path.name}: the download differs from the pinned file")
                path.write_bytes(payload)
            if hashlib.sha256(path.read_bytes()).hexdigest() != sums[path.name]:
                raise ValueError(f"{path.name} differs from the pinned GIFT-Eval file")
    return folder


def gift_ratios(root) -> pd.DataFrame:
    """Per configuration and model: the ratio of its MASE and WQL to those of seasonal naive, with the domain."""
    folder = gift_sources(root)
    base = pd.read_csv(folder / "Seasonal_Naive_all_results.csv").set_index("dataset")
    rows = []
    for model, label, group in GIFT_MODELS:
        frame = pd.read_csv(folder / f"{_safe(model)}_all_results.csv").set_index("dataset")
        if set(frame.index) != set(base.index):
            raise ValueError(f"{model} does not cover the same configurations as seasonal naive")
        frame = frame.reindex(base.index)
        config = json.loads((folder / f"{_safe(model)}_config.json").read_text())
        part = pd.DataFrame({"configuration": base.index, "model": label, "group": group,
                             "domain": base["domain"].to_numpy(),
                             "overlap flag": config.get("testdata_leakage", "unknown")})
        for short, column in GIFT_METRICS.items():
            part[f"{short} ratio"] = frame[column].to_numpy(float) / base[column].to_numpy(float)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def geometric_mean(x) -> float:
    x = np.asarray(x, float)
    return float(np.exp(np.mean(np.log(x))))


# ------------------------------------------------------------------------------------------------- Monash
BOLT_ID, BOLT_REVISION = "amazon/chronos-bolt-small", "a910a04544e1ca518777f0ebc30f0ca2a0ea08bb"


def statistical_models(season: int) -> dict:
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta, SeasonalNaive
    return {"Seasonal naive": SeasonalNaive(season_length=season), "AutoETS": AutoETS(season_length=season),
            "AutoTheta": AutoTheta(season_length=season),
            "AutoARIMA": AutoARIMA(season_length=season, max_p=3, max_q=3, max_P=1, max_Q=1, max_order=5,
                                   stepwise=True, approximation=True)}


def run_statistical(history: pd.DataFrame, info, n_jobs: int = -1) -> tuple[dict, dict]:
    """Fit the four models to every series; returns {model: {series: (point, quantiles)}} and seconds per model."""
    from statsforecast import StatsForecast
    out, seconds = {}, {}
    for name, model in statistical_models(info.season).items():
        start = time.perf_counter()
        sf = StatsForecast(models=[model], freq=info.freq, n_jobs=n_jobs)
        pred = sf.forecast(df=history, h=info.horizon, level=[20, 40, 60, 80])
        seconds[name] = time.perf_counter() - start
        col = [c for c in pred.columns if c not in ("unique_id", "ds") and "-lo-" not in c and "-hi-" not in c][0]
        res = {}
        for sid, p in pred.groupby("unique_id", sort=False):
            lower = [p[f"{col}-lo-{lv}"].to_numpy(float) for lv in (80, 60, 40, 20)]
            upper = [p[f"{col}-hi-{lv}"].to_numpy(float) for lv in (20, 40, 60, 80)]
            q = np.sort(np.vstack([*lower, p[col].to_numpy(float), *upper]), axis=0)
            res[str(sid)] = (p[col].to_numpy(float), q)
        out[name] = res
    return out, seconds


def run_bolt(history: pd.DataFrame, info, batch_size: int = 256) -> tuple[dict, float]:
    """Chronos-Bolt-Small, zero-shot: the nine quantiles straight from the model; the median is the point forecast."""
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(BOLT_ID, revision=BOLT_REVISION, device_map="cpu",
                                               torch_dtype=torch.float32)
    ids, contexts = [], []
    for sid, g in history.groupby("unique_id", sort=False):
        ids.append(str(sid))
        contexts.append(torch.tensor(g["y"].to_numpy(), dtype=torch.float32))
    start = time.perf_counter()
    res = {}
    for i in range(0, len(ids), batch_size):
        q, _ = pipe.predict_quantiles(contexts[i:i + batch_size], prediction_length=info.horizon,
                                      quantile_levels=list(TAUS))
        q = q.numpy()                                   # (batch, horizon, 9)
        for j, sid in enumerate(ids[i:i + batch_size]):
            qs = np.sort(q[j].T, axis=0)
            res[sid] = (qs[4], qs)
    return res, time.perf_counter() - start


def score_monash(history: pd.DataFrame, test: pd.DataFrame, forecasts: dict, info) -> pd.DataFrame:
    """MASE (seasonal scale), WQL and 80% coverage per series and model, plus each model's ratio to seasonal naive."""
    hist = {str(k): g["y"].to_numpy() for k, g in history.groupby("unique_id", sort=False)}
    act = {str(k): g["y"].to_numpy() for k, g in test.groupby("unique_id", sort=False)}
    rows = []
    for model, res in forecasts.items():
        for sid, (point, q) in res.items():
            h, y = hist[sid], act[sid]
            lag = info.season if len(h) > info.season else 1
            scale_ok = np.mean(np.abs(h[lag:] - h[:-lag])) > 0
            has_q = bool(np.isfinite(q).all())          # False for a point-only model
            rows.append({"model": model, "series": sid,
                         "MASE": mase(y, point, h, lag) if scale_ok else np.nan,
                         "WQL": wql(y, q, TAUS) if has_q and np.abs(y).sum() > 0 else np.nan,
                         "coverage 80%": float(np.mean((y >= q[0]) & (y <= q[-1]))) if has_q else np.nan,
                         "abs error": float(np.abs(y - point).sum()), "abs actual": float(np.abs(y).sum()),
                         "quantile loss": float(2 * sum(pinball(y, q[k], t).sum() for k, t in enumerate(TAUS))
                                                / len(TAUS)) if has_q else np.nan})
    return pd.DataFrame(rows)
