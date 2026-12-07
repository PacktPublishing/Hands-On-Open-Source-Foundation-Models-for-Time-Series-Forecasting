# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""TTM-r2 (IBM Granite, Apache-2.0): a 0.8M-weight forecaster made to be fine-tuned.

TinyTimeMixer is not a transformer: it is an MLP-Mixer over patches (Ekambaram et al., 2024). A backbone of mixer
blocks mixes information along time (across patches) and along features (inside a patch); a small decoder of
mixer blocks and a linear head turn the result into the forecast. ``ibm-granite/granite-timeseries-ttm-r2`` holds
one set of weights per (context length, prediction length) pair; ``tsfm_public.toolkit.get_model`` picks the
branch, and Chapter 3 used the 512-step context with the 48-step branch for horizons up to 48 and the 96-step
branch beyond. A forward pass with ``future_values`` returns an MSE loss; IBM's fine-tuning recipe freezes the
backbone and trains decoder and head with the Hugging Face ``Trainer``.

We fine-tune each branch the chapter needs (48 for every monthly horizon and for 7 to 30 days; 96 for 60 and 90
days) with the chapter's own loop, on the same standardised scale as Chapter 3's forecasts: each window is
divided by its context's mean and standard deviation, and the loss is the mean squared error over the observed
target steps. Strategies: ``head`` (IBM's recipe: backbone frozen, decoder and head train), ``full`` and
``bitfit``. TTM forecasts points only, so it has no interval scores.
"""
from __future__ import annotations

import numpy as np
import torch

from ch03_zeroshot.models.ibm import TTM

from ..strategies import FamilySpec
from .base import FineTuneAdapter, pick_device

BRANCHES = (48, 96)


def branch_for(horizon: int) -> int:
    return next(b for b in BRANCHES if horizon <= b)


class _Predictor(TTM):
    """Chapter 3's TTM forecaster, reading the installed (pretrained or fine-tuned) network of each branch."""

    def __init__(self, owner, **kw):
        super().__init__(**kw)
        self.owner = owner

    def _get(self, horizon):
        return self.owner.installed[branch_for(horizon)]


class TTMFT(FineTuneAdapter):
    key = "ttm"
    native = True            # several networks (one per branch); each is trained with the chapter's loop
    guard = False            # that loop already keeps the zero-shot weights when validation does not improve
    supports_mps = True
    train_context = 512
    # IBM's TTM recipes train at about 1e-3 with the backbone frozen; a 0.8M-weight network needs larger steps
    # than the chapter's defaults for 50M+ transformers
    learning_rates = {"head": 1e-3, "bitfit": 1e-3, "full": 1e-4, "partial": 3e-4}
    family = FamilySpec(head=("head",), blocks=("backbone",), lora_targets=(),
                        extra_trainable_with_head=("decoder",))

    def __init__(self, device=None, **kwargs):
        self.device = pick_device(device)
        if self.device == "mps" and not self.supports_mps:
            self.device = "cpu"
        self.zs = _Predictor(self, device=self.device)
        self.name = self.zs.name
        self.nets, self.installed, self.current = {}, {}, None

    def load(self):
        from tsfm_public.toolkit.get_model import get_model

        self.zs.load()
        for b in BRANCHES:
            self.nets[b] = get_model(self.zs.checkpoint, context_length=512, prediction_length=b).to(self.device).eval()
        self.installed = dict(self.nets)
        return self

    # -- state: one network per branch ----------------------------------------------------------
    def state(self):
        return dict(self.installed)

    def install(self, nets):
        self.installed = dict(nets)

    def network(self):
        return self.nets[self.current or BRANCHES[0]]

    def target_length(self, prot) -> int:
        return int(min(prot.train_target, self.current or BRANCHES[0]))

    def loss(self, net, windows):
        dev = next(net.parameters()).device
        X = windows.context[:, 0, -512:].astype(np.float32)
        if X.shape[1] < 512:
            X = np.concatenate([np.full((len(X), 512 - X.shape[1]), np.nan, np.float32), X], axis=1)
        Y = windows.target[:, 0, :].astype(np.float32)
        obs = ~np.isnan(X)
        mu, sd = np.nanmean(X, 1, keepdims=True), np.nanstd(X, 1, keepdims=True) + 1e-8
        Xs, Ys = np.nan_to_num((X - mu) / sd), (Y - mu) / sd
        kw = {"past_observed_mask": torch.tensor(obs[:, :, None], dtype=torch.float32, device=dev)}
        if getattr(net.config, "resolution_prefix_tuning", False):
            from tsfm_public.toolkit.time_series_preprocessor import DEFAULT_FREQUENCY_MAPPING

            kw["freq_token"] = torch.full((len(X),), DEFAULT_FREQUENCY_MAPPING.get(self.freq, 0), dtype=torch.long,
                                          device=dev)
        out = net(past_values=torch.tensor(Xs[:, :, None], device=dev), **kw).prediction_outputs[:, :Y.shape[1], 0]
        target = torch.tensor(Ys, device=dev)
        mask = ~torch.isnan(target)
        return ((out - torch.nan_to_num(target)) ** 2 * mask).sum() / mask.sum().clamp(min=1)

    def native_fit(self, frame, manifest, plan, prot, cfg, strategy, mode="full", steps=None, log=print):
        from ..runner import fine_tune

        self.freq = plan["freq"]
        need = sorted({branch_for(int(h)) for h in manifest["horizon"].unique()})
        nets, records = dict(self.installed), {}
        for b in need:
            self.current = b
            log(f"  TTM branch 512-{b}: training target {self.target_length(prot)} steps")
            nets[b], records[b] = fine_tune(self, frame, manifest, plan, prot, cfg, strategy, mode=mode, steps=steps,
                                            log=log)
        self.current = None
        first = records[need[0]]
        record = {"strategy": strategy, "spec": first["spec"],
                  "parameters": {k: sum(r["parameters"][k] for r in records.values()) for k in ("total", "trainable")},
                  "train": {**first["train"],
                            "seconds": round(sum(r["train"]["seconds"] for r in records.values()), 1),
                            "branches": {str(b): r["train"] for b, r in records.items()}}}
        p = record["parameters"]
        p["share_percent"] = round(100 * p["trainable"] / max(p["total"], 1), 4)
        return nets, record

    def capabilities(self) -> dict:
        return {"multivariate": False, "past_covariates": False, "future_covariates": False}
