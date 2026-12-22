"""The neural forecasters of Notebook 04, trained with neuralforecast on both transformers at once.

Every model is trained once on the hours before the first forecast origin (row 11,520, the end of the ETT validation
split), with fixed weights afterwards; at each origin it reads the latest history as its context, as the Forecasting
Zoo does. The loads enter only as past inputs and the calendar as future inputs, so nothing from the forecast window is
used.
"""
from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd

from .scores import TAUS
from .statistical import LEVELS, quantiles_from_intervals

LOADS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
CALENDAR = ["hour", "dow"]
INPUT_SIZE = 192
MAX_STEPS = 500
SEED = 1


def long_frame(frames: dict) -> pd.DataFrame:
    """Both transformers in long format: the target ``y``, the six loads and the calendar scaled to [-0.5, 0.5]."""
    parts = []
    for name, frame in frames.items():
        part = pd.DataFrame({"unique_id": name, "ds": frame["date"], "y": frame["OT"].astype(float)})
        for c in LOADS:
            part[c] = frame[c].astype(float)
        part["hour"] = part["ds"].dt.hour / 23 - 0.5
        part["dow"] = part["ds"].dt.dayofweek / 6 - 0.5
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def make_models(horizon: int, max_steps: int = MAX_STEPS) -> dict:
    """The four models, each with a probabilistic loss so that it returns the nine quantiles of the WQL."""
    from neuralforecast.losses.pytorch import DistributionLoss, MQLoss
    from neuralforecast.models import NBEATS, NHITS, TFT, DeepAR

    common = dict(h=horizon, input_size=INPUT_SIZE, max_steps=max_steps, learning_rate=1e-3, scaler_type="standard",
                  random_seed=SEED, early_stop_patience_steps=-1, accelerator="cpu", devices=1, logger=False,
                  enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    quantile_loss = MQLoss(quantiles=list(TAUS))
    return {
        "N-BEATS (interpretable)": NBEATS(**common, loss=quantile_loss, stack_types=["trend", "seasonality"],
                                          n_blocks=[1, 1], mlp_units=[[256, 256]] * 2, n_polynomials=2,
                                          n_harmonics=2, windows_batch_size=64, alias="NBEATS"),
        "N-HiTS": NHITS(**common, loss=quantile_loss, n_blocks=[1, 1, 1], mlp_units=[[128, 128]] * 3,
                        windows_batch_size=64, alias="NHITS"),
        "TFT": TFT(**{**common, "input_size": 168}, loss=quantile_loss, hidden_size=16, n_head=4,
                   hist_exog_list=LOADS, futr_exog_list=CALENDAR, windows_batch_size=32, alias="TFT"),
        "DeepAR": DeepAR(**common, loss=DistributionLoss("StudentT", level=list(LEVELS), num_samples=200),
                         lstm_hidden_size=64, lstm_n_layers=2, futr_exog_list=CALENDAR, windows_batch_size=64,
                         alias="DeepAR"),
    }


def quiet():
    """Silence the import messages of neuralforecast's optional tuning backend and the training logs of PyTorch
    Lightning, so that the notebook shows only results."""
    import contextlib
    import io
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        import neuralforecast.models  # noqa: F401  (its optional tuning backend logs on import)
    for name in list(logging.root.manager.loggerDict):
        if name.split(".")[0] in ("pytorch_lightning", "lightning", "lightning_fabric", "ray"):
            logging.getLogger(name).setLevel(logging.ERROR)


def fit(model, long: pd.DataFrame, train_end: int):
    """Train one model on the first ``train_end`` hours of each series; returns the NeuralForecast object and seconds."""
    from neuralforecast import NeuralForecast
    nf = NeuralForecast(models=[model], freq="h")
    start = time.perf_counter()
    nf.fit(df=long.groupby("unique_id").head(train_end), val_size=0)
    return nf, time.perf_counter() - start


def forecast(nf, long: pd.DataFrame, origin: int, horizon: int) -> dict:
    """Forecast ``horizon`` hours after ``origin`` for each series: point (the median) and the nine quantiles."""
    history = long.groupby("unique_id").head(origin)
    future = long.groupby("unique_id", group_keys=False).apply(lambda g: g.iloc[origin:origin + horizon])
    pred = nf.predict(df=history, futr_df=future[["unique_id", "ds", *CALENDAR]])
    alias = nf.models[0].alias
    out = {}
    for name, p in pred.groupby("unique_id"):
        if f"{alias}-lo-80" in p.columns:          # DeepAR: median and central intervals
            bounds = {f"{k}-{lv}": p[f"{alias}-{k}-{lv}"].to_numpy(float) for k in ("lo", "hi") for lv in LEVELS}
            q = quantiles_from_intervals({"mean": p[f"{alias}-median"].to_numpy(float), **bounds})
            out[name] = {"point": q[4], "quantiles": q, "crossed": 0.0}
        else:                                     # MQLoss: one column per quantile, which can cross
            cols = [c for c in p.columns if c.startswith(alias)]
            raw = np.vstack([p[c].to_numpy(float) for c in cols])
            crossed = float(np.mean((np.diff(raw, axis=0) < 0).any(axis=0)))
            # the model's own median is the point forecast; the quantiles are sorted (rearranged) for the WQL
            out[name] = {"point": raw[4], "quantiles": np.sort(raw, axis=0), "crossed": crossed}
    return out


def nbeats_components(model, context) -> dict:
    """Split the interpretable N-BEATS forecast into level, trend and seasonality (in °C, median quantile).

    This repeats the model's forward pass by hand: standardise the input window as the model's scaler does, start the
    forecast at the last value, add the forecast of the trend block and of the seasonality block (each fitted to what the
    blocks before it left in the input), then undo the scaling.
    """
    import torch

    x = torch.tensor(np.asarray(context, np.float32)[-model.input_size:])
    mean = x.mean()
    std = torch.sqrt(((x - mean) ** 2).mean())
    std = (std if std > 0 else torch.tensor(1.0)) + 1e-6
    residuals = ((x - mean) / std).flip(0)[None, :]
    parts = {"level": np.full(model.h, float(x[-1]))}
    model.eval()
    with torch.no_grad():
        for name, block in zip(["trend", "seasonality"], model.blocks):
            backcast, block_forecast = block(insample_y=residuals)
            residuals = residuals - backcast
            parts[name] = (block_forecast[0, :, 4] * std).numpy()   # the median (quantile 0.5) output
    return parts


def tft_importance(model) -> pd.DataFrame:
    """Mean variable-selection weight of each past and future input of the TFT, from its last prediction."""
    imp = model.feature_importances()
    past = imp["Past variable importance over time"].mean().rename("past inputs")
    future = imp["Future variable importance over time"].mean().rename("future inputs")
    return pd.concat([past, future], axis=1)
