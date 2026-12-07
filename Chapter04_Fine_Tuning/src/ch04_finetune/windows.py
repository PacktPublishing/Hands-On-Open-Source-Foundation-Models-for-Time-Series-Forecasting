# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Training and validation windows.

Training uses random (context, target) windows sliced from the training rows, the recipe of Chronos-2's ``fit``
and of the TimesFM 2.5 LoRA example: every step sees new windows, so a few hundred steps cover a long history
without growing the cost. Validation uses the fixed Chapter 3 validation windows, each with the context the model
will have at a real forecast origin.

Arrays are (C, T): C channels (one target, several targets, or targets followed by covariates) over T rows.
Missing context at the start of a short series is left-padded with NaN; every model used here treats NaN as
"not observed".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def left_pad(rows: list[np.ndarray], length: int | None = None) -> np.ndarray:
    """Stack (C, t_i) arrays into (N, C, L), left-padding with NaN; L = the longest t_i unless given."""
    L = length or max(r.shape[-1] for r in rows)
    C = rows[0].shape[0]
    out = np.full((len(rows), C, L), np.nan, np.float32)
    for k, r in enumerate(rows):
        r = r[:, -L:]
        out[k, :, L - r.shape[-1]:] = r
    return out


@dataclass
class Windows:
    context: np.ndarray        # (N, C, L), NaN where not observed
    target: np.ndarray         # (N, C, H), NaN where not observed
    series: list               # which series each window comes from (for reports)
    starts: list | None = None  # row (within the series' training array) of each window's first target step

    def __len__(self):
        return len(self.context)


class WindowSampler:
    """Seeded random windows from a list of (C, T) training arrays.

    context: longest context of a window; min_past: shortest context (windows starting earlier are skipped);
    target: target length. A series offers every start s with min_past <= s <= T - target; series are drawn in
    proportion to how many starts they offer, so a long series is not under-sampled.
    """

    def __init__(self, arrays: list[np.ndarray], context: int, target: int, min_past: int, seed: int = 0,
                 names: list | None = None):
        self.arrays = [np.asarray(a, np.float32).reshape(-1, np.asarray(a).shape[-1]) for a in arrays]
        self.context, self.target, self.min_past = int(context), int(target), int(min_past)
        self.names = names or list(range(len(arrays)))
        self.starts = [max(0, a.shape[-1] - self.target - self.min_past + 1) for a in self.arrays]
        if sum(self.starts) == 0:
            raise ValueError(f"no training window fits: series lengths {[a.shape[-1] for a in self.arrays]}, "
                             f"min_past {self.min_past}, target {self.target}")
        self.p = np.asarray(self.starts, float) / sum(self.starts)
        self.rng = np.random.default_rng(seed)

    def sample(self, n: int) -> Windows:
        which = self.rng.choice(len(self.arrays), size=n, p=self.p)
        ctx, tgt, starts = [], [], []
        for i in which:
            a = self.arrays[i]
            s = self.min_past + int(self.rng.integers(0, self.starts[i]))     # first target row
            ctx.append(a[:, max(0, s - self.context):s])
            tgt.append(a[:, s:s + self.target])
            starts.append(s)
        return Windows(left_pad(ctx, self.context), np.stack(tgt), [self.names[i] for i in which], starts)


def validation_windows(arrays: list[np.ndarray], val_rows, context: int | None, names=None) -> Windows:
    """Fixed validation windows: for every Chapter 3 validation row and every array, the context up to the row's
    origin (at most ``context`` rows; None = all) and the next ``n_test`` rows as target."""
    ctx, tgt, who = [], [], []
    for _, r in val_rows.iterrows():
        t, h = int(r["n_context"]), int(r["n_test"])
        for j, a in enumerate(arrays):
            a = np.asarray(a, np.float32).reshape(-1, np.asarray(a).shape[-1])
            lo = 0 if context is None else max(0, t - context)
            ctx.append(a[:, lo:t])
            tgt.append(a[:, t:t + h])
            who.append((names or list(range(len(arrays))))[j])
    return Windows(left_pad(ctx), np.stack(tgt), who)
