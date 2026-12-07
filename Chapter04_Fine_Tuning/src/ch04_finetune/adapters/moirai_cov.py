# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Moirai-1.1 small fine-tuned with its covariates on D2 and D4 (Notebook 11c).

Moirai needs no new layers to read covariates: any-variate attention flattens the target and every covariate into
one sequence of patches and tells them apart by a learned variate bias, so a covariate is simply one more variate.
``uni2ts`` 2.0.0 passes the two kinds as separate inputs (``MoiraiForecast._convert`` in
``uni2ts/model/moirai/forecast.py``, read for this module):

* ``feat_dynamic_real``: known over the context *and* the forecast period (D2's calendar terms and day length);
* ``past_feat_dynamic_real``: known over the context only (D2's wavelet, NAO and AO series, D4's three drivers).

Both get ``prediction_mask = 0`` on every patch, so the loss never asks the model to forecast a covariate: it is
the negative log-likelihood of the target patches only, as in Notebook 06. The training windows carry every
channel; the loss passes the context and future of the known-future channels, and the context alone of the
past-only channels. The test forecasts go through Chapter 3's Moirai adapter, which passes the same covariates
in the same two roles, so the zero-shot run reproduces Chapter 3's covariate run of Moirai-1.1 on D2 and D4.

D4's five metals stay one multivariate group (target dimension 5) with the three drivers beside them, as in
Chapter 3. The pretrained weights, strategies, learning rates and patch size are Notebook 06's.
"""
from __future__ import annotations

import numpy as np
import torch

from .base import pick_device
from .moirai import PATCH, MoiraiFT


class MoiraiCovFT(MoiraiFT):
    key = "moirai11_cov"

    def __init__(self, device=None, **kwargs):
        from ch03_zeroshot.models import get_model

        self.device = pick_device(device)
        if self.device == "mps" and not self.supports_mps:
            self.device = "cpu"
        self.zs = get_model("moirai11", device=self.device, **kwargs)       # Chapter 3's Moirai-1.1 adapter
        self.name = self.zs.name
        self.n_target = self.n_known = self.n_past = None

    def prepare(self, plan):
        """The channel layout of the dataset: targets (one group), known-future and past-only covariates."""
        self.n_target = len(plan["targets"]) if plan["joint"] else 1
        self.n_known, self.n_past = len(plan["known_future"]), len(plan["past_only"])
        if not plan["joint"] and len(plan["targets"]) > 1:
            raise ValueError("Moirai reads several targets as one multivariate group")
        return self

    def capabilities(self) -> dict:
        return {"multivariate": True, "past_covariates": True, "future_covariates": True}

    def _columns(self, plan):
        return [list(plan["targets"]) + list(plan["known_future"]) + list(plan["past_only"])]

    def loss(self, net, windows):
        from uni2ts.model.moirai import MoiraiForecast

        nt, nk, npast = self.n_target, self.n_known, self.n_past
        ctx = np.moveaxis(windows.context, 1, 2)            # (B, L, C)
        tgt = np.moveaxis(windows.target, 1, 2)             # (B, H, C)
        full = np.concatenate([ctx, tgt], axis=1)           # (B, L + H, C)
        L, H = ctx.shape[1], tgt.shape[1]
        y = full[..., :nt]
        observed = ~np.isnan(y)
        first = np.argmax(observed.any(axis=2), axis=1)     # left padding: steps before the first observed target
        is_pad = np.arange(full.shape[1])[None, :] < first[:, None]
        dev = next(net.parameters()).device
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)   # noqa: E731
        kw = {}
        if nk:
            known = full[..., nt:nt + nk]
            kw.update(feat_dynamic_real=t(np.nan_to_num(known)),
                      observed_feat_dynamic_real=t(~np.isnan(known), torch.bool))
        if npast:
            past = ctx[..., nt + nk:]
            kw.update(past_feat_dynamic_real=t(np.nan_to_num(past)),
                      past_observed_feat_dynamic_real=t(~np.isnan(past), torch.bool))
        wrapper = MoiraiForecast(module=net, prediction_length=H, context_length=L, patch_size=PATCH,
                                 target_dim=nt, feat_dynamic_real_dim=nk, past_feat_dynamic_real_dim=npast,
                                 num_samples=1)
        loss = wrapper._val_loss(PATCH, target=t(np.nan_to_num(y)), observed_target=t(observed, torch.bool),
                                 is_pad=t(is_pad, torch.bool), **kw)
        return loss.mean()
