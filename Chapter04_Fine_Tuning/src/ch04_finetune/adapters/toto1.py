# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Toto-1.0 (Datadog, Apache-2.0) fine-tuned on the loss of ``toto-ts``'s own fine-tuning module.

``toto-ts`` 0.2.0 ships ``toto.model.lightning_module.TotoForFinetuning`` and the script
``toto/scripts/finetune_toto.py`` (checked in the installed package). A training example is one window of the
series; the input is its first part and the target is the same window shifted forward by one patch (64 steps),
so every position learns to predict the value 64 steps ahead from what came before (a causal, next-patch
objective). The loss is the one Toto was pretrained with (``toto/model/losses.py``, ``CombinedLoss``)::

    loss = 0.575 * NLL(mixture of 24 Student's t, scaled target) + 0.425 * Cauchy-type robust loss(mean, target)

where the target is scaled by the model's causal patch mean and standard deviation, and the robust part is
Barron's general loss with alpha = 0 and delta = 0.1, applied to the mixture's mean. During training every
observed target step counts; during validation only the steps after the context (the real forecast), as in
``TotoForFinetuning``. We compute exactly this inside the chapter's loop. The learning rate is the module's
default, 1e-4 (its schedule is warm-up, constant, then decay to 1e-5; ours is warm-up then cosine).

The network: a linear patch embedding (patches of 64 steps), twelve transformer layers (hidden size 768; eleven
attend over time with a causal mask, the last one across variates), and a projection to a mixture of 24
Student's t distributions. 151.3M weights.
"""
from __future__ import annotations

import numpy as np
import torch

from ..strategies import FamilySpec
from .base import FineTuneAdapter

PATCH = 64


class Toto1FT(FineTuneAdapter):
    key = "toto1"
    channel_independent = False          # Toto reads the five metals of D3 as one group
    supports_mps = False
    native_target = PATCH
    family = FamilySpec(head=("output_distribution", "unembed"),
                        blocks=tuple(f"transformer.layers.{i}" for i in range(12)),
                        lora_targets=("wQKV", "wO"))
    learning_rates = {"full": 1e-4, "lpft": 1e-4, "partial": 1e-4}
    # 151M weights: a CPU-sized budget (see Notebook 07)
    train_batch_size = 16
    train_context = 512
    full_steps = 200

    def network(self):
        return self.zs._model.model

    def set_network(self, net):
        self.zs._model.model = net

    def clone(self, net):
        """A trainable copy (Toto's backbone cannot be deep-copied: it holds a staticmethod)."""
        from toto.model.toto import Toto

        new = Toto.from_pretrained(self.zs.checkpoint).model.to(self.device)
        new.load_state_dict(net.state_dict())
        return new

    def loss(self, net, windows):
        from toto.model.losses import CombinedLoss

        ctx, tgt = windows.context, windows.target                     # (B, V, L), (B, V, H)
        full = np.concatenate([ctx, tgt], axis=-1)
        L, H = ctx.shape[-1], tgt.shape[-1]
        # Next-patch pairs as in TotoForFinetuning: the input is the context (and, for a target longer than one
        # patch, the part of the target that precedes its last patch); the target is the window shifted one patch
        # forward. Steps beyond the end of a window shorter than one patch are missing and never scored, so the
        # last input patch ends at the forecast origin and its outputs are the forecasts 1 to H steps ahead.
        n_in = L + max(0, H - PATCH)
        inp, out = full[..., :n_in], full[..., PATCH:PATCH + n_in]
        if out.shape[-1] < n_in:
            out = np.concatenate([out, np.full(out.shape[:-1] + (n_in - out.shape[-1],), np.nan, np.float32)], axis=-1)
        pos = np.arange(PATCH, PATCH + n_in)                           # index in `full` of each target step
        pad = (-n_in) % PATCH                                          # whole patches: pad on the left
        if pad:
            inp = np.concatenate([np.full(inp.shape[:-1] + (pad,), np.nan, np.float32), inp], axis=-1)
            out = np.concatenate([np.full(out.shape[:-1] + (pad,), np.nan, np.float32), out], axis=-1)
            pos = np.concatenate([np.full(pad, -1), pos])
        dev = next(net.parameters()).device
        x = torch.as_tensor(np.nan_to_num(inp), dtype=torch.float32, device=dev)
        mask_in = torch.as_tensor(~np.isnan(inp), device=dev)
        y = torch.as_tensor(np.nan_to_num(out), dtype=torch.float32, device=dev)
        mask = ~np.isnan(out)
        if not net.training:                                           # validation: the forecast steps only
            mask = mask & (pos >= L)[None, None, :]
        mask = torch.as_tensor(mask, device=dev)
        res = net(x, mask_in, torch.zeros_like(x))
        eps = torch.finfo(torch.float32).eps
        scaled = (y - res.loc) / (res.scale + eps)
        loss = CombinedLoss()(res.distribution, scaled) * mask
        return loss.sum() / (mask.sum() + eps)

    def capabilities(self) -> dict:
        return {"multivariate": True, "past_covariates": False, "future_covariates": False}
