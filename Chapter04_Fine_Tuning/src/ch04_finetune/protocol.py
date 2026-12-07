# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""The leakage-safe fine-tuning protocol (plan Section 2).

A model is fine-tuned once per dataset and then forecasts every test window of Chapter 3's split manifest. Three
blocks of rows matter, in time order:

    training rows  |  validation windows  |  cut  |  test windows (Chapter 3)

* the **cut** is the first day of the dataset's earliest test window; nothing on or after it is ever read for
  training, early stopping or any choice;
* the **validation windows** are Chapter 3's ``validation_rows``: back-to-back windows that end at the cut;
* **training targets** end before the first validation target.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ch03_dataprep.config import DATASETS, grain_key
from ch03_zeroshot.data import validation_rows


@dataclass
class Protocol:
    dataset: str
    grain: str                 # "daily" (daily and trading-day data) or "monthly"
    cut: int                   # rows before the earliest test window
    cut_date: pd.Timestamp     # first day of the earliest test window
    val_rows: pd.DataFrame     # Chapter 3 validation windows (split-manifest layout)
    val_start: int             # row of the first validation target
    train_lo: int              # first training row read
    train_hi: int              # training rows are [train_lo, train_hi); train_hi == val_start
    val_horizon: int
    train_target: int
    train_context: int
    min_past: int

    @property
    def n_train(self) -> int:
        return self.train_hi - self.train_lo

    def summary(self, frame) -> dict:
        idx = frame.index
        return {"dataset": self.dataset, "grain": self.grain,
                "training rows": f"{idx[self.train_lo].date()} to {idx[self.train_hi - 1].date()} ({self.n_train:,})",
                "validation": (f"{len(self.val_rows)} x {self.val_horizon} steps, "
                               f"{idx[self.val_start].date()} to {idx[self.cut - 1].date()}"),
                "cut (first test day)": str(self.cut_date.date()),
                "rows before the cut": self.cut}


def cut_index(frame: pd.DataFrame, manifest: pd.DataFrame) -> int:
    """Rows strictly before the earliest test window of the dataset."""
    first_test = pd.Timestamp(manifest["test_start"].min())
    return int(np.searchsorted(frame.index, first_test, side="left"))


def make_protocol(frame: pd.DataFrame, manifest: pd.DataFrame, cfg: dict, max_train_rows="config") -> Protocol:
    """The protocol of one dataset from Chapter 3's frame and manifest and the ``protocol`` block of the config.

    max_train_rows: "config" uses the configured cap; an int or None overrides it (the data-budget experiments).
    """
    name = str(manifest["dataset"].iloc[0])
    grain = grain_key(name)
    p = cfg["protocol"]
    v = p["validation"][grain]
    cut = cut_index(frame, manifest)
    val = validation_rows(frame, manifest, int(v["horizon"]), windows=int(v["windows"]))
    val_start = int(val["n_context"].min())
    assert val_start + int(v["windows"]) * int(v["horizon"]) == cut, "validation windows must end at the cut"
    cap = p["max_train_rows"][grain] if max_train_rows == "config" else max_train_rows
    lo = 0 if cap is None else max(0, val_start - int(cap))
    return Protocol(dataset=name, grain=grain, cut=cut, cut_date=pd.Timestamp(frame.index[cut]), val_rows=val,
                    val_start=val_start, train_lo=lo, train_hi=val_start, val_horizon=int(v["horizon"]),
                    train_target=int(p["train_target"][grain]), train_context=int(p["train_context"][grain]),
                    min_past=int(p["min_past"][grain]))


def assert_no_leakage(prot: Protocol, frame: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """Checks that no training or validation value reaches into a test window."""
    first_test = pd.Timestamp(manifest["test_start"].min())
    assert frame.index[prot.cut] == first_test, "the cut is not the first test day"
    assert prot.train_hi <= prot.val_start, "training rows overlap the validation windows"
    assert frame.index[prot.train_hi - 1] < frame.index[prot.val_start], "training ends after validation starts"
    last_val = pd.Timestamp(prot.val_rows["test_end"].max())
    assert last_val < first_test, "a validation window reaches into the test period"
    assert (prot.val_rows["context_end"] < first_test).all(), "a validation context reaches into the test period"
    assert pd.Timestamp(prot.val_rows["test_end"].max()) == frame.index[prot.cut - 1], "validation must end at the cut"


def timeline(frame: pd.DataFrame, manifest: pd.DataFrame, prot: Protocol) -> pd.DataFrame:
    """One row per block (training, validation, every test window) with its dates: the data behind Figure 4.0a."""
    idx = frame.index
    rows = [{"block": "training", "start": idx[prot.train_lo], "end": idx[prot.train_hi - 1], "horizon": None,
             "window": None},
            {"block": "validation", "start": idx[prot.val_start], "end": idx[prot.cut - 1],
             "horizon": prot.val_horizon, "window": None}]
    for _, r in manifest.iterrows():
        rows.append({"block": "test", "start": r["test_start"], "end": r["test_end"], "horizon": int(r["horizon"]),
                     "window": int(r["window"])})
    return pd.DataFrame(rows)


def targets_of(name: str) -> list[str]:
    return list(DATASETS[name]["targets"])
