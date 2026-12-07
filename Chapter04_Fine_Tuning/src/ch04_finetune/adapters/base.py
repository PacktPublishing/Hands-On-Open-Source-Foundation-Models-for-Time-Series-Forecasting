# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""The fine-tuning adapter contract.

A fine-tuning adapter wraps the Chapter 3 zero-shot adapter of the same model (``self.zs``). It exposes the
network that trains, the model's own training loss, and the windows it trains on; forecasting always goes through
the Chapter 3 adapter, so a fine-tuned model forecasts exactly like the zero-shot one, from the same inputs, in the
same format. The only difference between the two is the weights.

    load()                       the Chapter 3 adapter loads the released checkpoint
    network() / set_network(n)   the torch module that trains (and the one forecasting uses)
    loss(net, windows)           the model's native training loss on a batch of windows
    training_arrays(...)         (C, T) arrays of training rows for the window sampler
    validation_arrays(...)       (C, T) arrays up to the cut for the fixed validation windows
"""
from __future__ import annotations

import numpy as np

from ..strategies import FamilySpec


def pick_device(prefer: str | None = None) -> str:
    """cuda if a GPU is present, else mps on Apple silicon (when the model supports it), else cpu."""
    import torch

    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():     # Apple silicon; adapters without MPS support fall back to cpu
        return "mps"
    return "cpu"


class FineTuneAdapter:
    key: str = ""                 # Chapter 3 registry key (ch03_zeroshot.models.REGISTRY)
    family: FamilySpec = None
    native_target: int | None = None    # longest target the model's training loss accepts
    channel_independent: bool = True    # one window per series (False: all targets in one window)
    supports_mps: bool = False

    def __init__(self, device: str | None = None, **kwargs):
        from ch03_zeroshot.models import get_model

        self.device = pick_device(device)
        if self.device == "mps" and not self.supports_mps:
            self.device = "cpu"
        self.zs = get_model(self.key, device=self.device, **kwargs)
        self.name = self.zs.name

    # -- loading and the trainable network --------------------------------------------
    def load(self):
        self.zs.load()
        return self

    def network(self):  # pragma: no cover - per model
        raise NotImplementedError

    def set_network(self, net):  # pragma: no cover - per model
        raise NotImplementedError

    def loss(self, net, windows):  # pragma: no cover - per model
        raise NotImplementedError

    # -- data --------------------------------------------------------------------------
    def target_length(self, prot) -> int:
        return int(min(prot.train_target, self.native_target or prot.train_target))

    def _columns(self, plan):
        return [[t] for t in plan["targets"]] if self.channel_independent or not plan["joint"] else [plan["targets"]]

    def training_arrays(self, frame, plan, prot):
        """One (C, T) array per series group over the training rows [train_lo, train_hi)."""
        arrays, names = [], []
        for cols in self._columns(plan):
            arrays.append(frame[cols].iloc[prot.train_lo:prot.train_hi].to_numpy(np.float32).T)
            names.append("+".join(cols))
        return arrays, names

    def validation_arrays(self, frame, plan, prot):
        """The same groups over every row before the cut (validation windows never read past it)."""
        arrays, names = [], []
        for cols in self._columns(plan):
            arrays.append(frame[cols].iloc[:prot.cut].to_numpy(np.float32).T)
            names.append("+".join(cols))
        return arrays, names

    def capabilities(self) -> dict:
        return {"multivariate": self.zs.supports_multivariate, "past_covariates": self.zs.supports_past_covariates,
                "future_covariates": self.zs.supports_future_covariates}
