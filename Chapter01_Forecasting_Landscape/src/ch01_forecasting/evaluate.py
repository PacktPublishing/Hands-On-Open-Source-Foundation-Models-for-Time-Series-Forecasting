"""Collect every forecast of Notebooks 01 to 04 into one table, for Notebook 05.

Notebooks 02, 03 and 04 save their forecasts in ``results/nb0X_forecasts.csv``; the Forecasting Zoo saved 128 sample
paths per forecast in ``results/*_samples.npz`` (ETTh1) and ``results/etth2/`` (ETTh2), from which the nine quantiles
are read here. Nothing is refitted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import ett_frame
from .scores import TAUS, quantiles_from_samples

QCOLS = [f"q{t:.1f}" for t in TAUS]
ZOO = {"autoarima": "AutoARIMA, full history (Zoo)", "nhits_normal": "N-HiTS (Zoo)",
       "chronos_t5_small": "Chronos-T5-Small (Zoo)"}
RENAME = {"AutoARIMA": "AutoARIMA, 12 weeks", "N-HiTS": "N-HiTS, global"}
FAMILY = {"Naive": "baseline", "Seasonal naive": "baseline", "AutoETS": "statistical",
          "Holt-Winters damped": "statistical", "AutoTheta": "statistical", "MSTL + ETS": "statistical",
          "TBATS": "statistical", "AutoARIMA, 12 weeks": "statistical",
          "AutoARIMA, full history (Zoo)": "statistical", "N-HiTS (Zoo)": "deep learning",
          "N-BEATS (interpretable)": "deep learning", "N-HiTS, global": "deep learning", "TFT": "deep learning",
          "DeepAR": "deep learning", "Chronos-T5-Small (Zoo)": "foundation model"}


def zoo_forecasts(root: Path, origins, horizon: int) -> pd.DataFrame:
    rows = []
    for data, folder in (("ETTh1", root / "results"), ("ETTh2", root / "results" / "etth2")):
        frame = ett_frame(data, root)
        y = frame["OT"].to_numpy()
        for slug, model in ZOO.items():
            with np.load(folder / f"{slug}_samples.npz", allow_pickle=False) as saved:
                for origin in origins:
                    q = quantiles_from_samples(saved[f"samples_{origin}"], TAUS)
                    part = pd.DataFrame({"data": data, "model": model, "origin": origin,
                                         "step": np.arange(1, horizon + 1),
                                         "date": frame["date"].iloc[origin:origin + horizon]
                                         .dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
                                         "actual": y[origin:origin + horizon], "point": saved[f"point_{origin}"]})
                    for i, c in enumerate(QCOLS):
                        part[c] = q[i]
                    rows.append(part)
    return pd.concat(rows, ignore_index=True)


def all_forecasts(root, origins, horizon: int) -> pd.DataFrame:
    """One row per data set, model, origin and step, with the actual value, point forecast and nine quantiles."""
    root = Path(root)
    parts = [pd.read_csv(root / "results" / f"nb0{k}_forecasts.csv") for k in (2, 3, 4)]
    parts.append(zoo_forecasts(root, origins, horizon))
    table = pd.concat(parts, ignore_index=True)
    table["model"] = table["model"].replace(RENAME)
    table["family"] = [FAMILY.get(m, "machine learning" if m.startswith("LightGBM") else "other")
                       for m in table["model"]]
    return table
