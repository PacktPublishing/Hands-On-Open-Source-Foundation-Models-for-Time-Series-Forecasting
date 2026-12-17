"""The ETTh1 window that every Chapter 2 architecture notebook follows.

The forecast origin is the first one of Chapter 1's Forecasting Zoo: row 11520 of ETTh1, the hour
that starts at midnight on 24 October 2017. Everything before it is the past; the model never sees
row 11520 or anything after it. Notebook 01 used the last 128 hours before this origin; the other
notebooks use the last 512 hours, the input length of the Forecasting Zoo, and the 96 hours that
follow for display only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ORIGIN = 11520      # first unseen row: 2017-10-24 00:00
CONTEXT = 512       # hours of history the models read (Chapter 1's Forecasting Zoo input length)
HORIZON = 96        # hours to forecast (Chapter 1's Forecasting Zoo horizon)
TARGET = "OT"       # oil temperature, degrees Celsius
LOADS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]   # high, middle and low useful/useless load


def load_ett(root: str | Path) -> pd.DataFrame:
    """ETTh1 as a DataFrame indexed by hour, after checking the file against its recorded SHA-256."""
    root = Path(root)
    path = root / "data" / "ETTh1.csv"
    expected = json.loads((root / "data" / "data_source.json").read_text())["sha256"]
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != expected:
        raise ValueError(f"{path} has SHA-256 {found}, expected {expected}: the data file has changed")
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


@dataclass
class Window:
    """One forecasting problem: the past a model may read and the future it must not see."""
    context: pd.Series            # OT over the context hours
    future: pd.Series             # OT over the next HORIZON hours (for plots and scores only)
    loads: pd.DataFrame           # the six load columns over the context hours (past-only covariates)
    calendar: pd.DataFrame        # hour-of-day features over context + horizon (known in advance)
    history: pd.Series            # a longer stretch of OT before the origin, for models with long lags

    @property
    def origin(self) -> pd.Timestamp:
        return self.future.index[0]

    def describe(self) -> pd.DataFrame:
        rows = [("Context", self.context.index[0], self.context.index[-1], len(self.context)),
                ("Forecast", self.future.index[0], self.future.index[-1], len(self.future))]
        return pd.DataFrame(rows, columns=["part", "first hour", "last hour", "hours"]).set_index("part")


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour of day as a point on a circle: 23:00 and 00:00 end up next to each other."""
    angle = 2 * np.pi * index.hour.to_numpy() / 24
    return pd.DataFrame({"hour_sin": np.sin(angle), "hour_cos": np.cos(angle)}, index=index)


def get_window(root: str | Path, context: int = CONTEXT, horizon: int = HORIZON, origin: int = ORIGIN,
               history: int = 2048) -> Window:
    ett = load_ett(root)
    if origin - max(context, history) < 0:
        raise ValueError("the window starts before the first row of ETTh1")
    past = ett.iloc[origin - context:origin]
    future = ett.iloc[origin:origin + horizon]
    assert past.index.max() < future.index.min()
    both = past.index.append(future.index)
    return Window(context=past[TARGET].astype("float32"), future=future[TARGET].astype("float32"),
                  loads=past[LOADS].astype("float32"), calendar=calendar_features(both),
                  history=ett[TARGET].iloc[origin - history:origin].astype("float32"))
