# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Moirai-1.1 small (Salesforce, CC-BY-NC-4.0 weights) fine-tuned on its own packed negative log-likelihood.

``uni2ts`` 2.0.0 fine-tunes Moirai with ``uni2ts.model.moirai.finetune.MoiraiFinetune``, a Lightning module driven
by Hydra configs; its loss is ``PackedNLLLoss``, the negative log-likelihood of the model's mixture distribution
(Student's t, normal, negative binomial and log-normal components) at the forecast patches. The same loss, per
window, is what ``MoiraiForecast._val_loss`` computes: it takes context and target as one sequence, cuts it into
patches, marks the target patches as the ones to predict, runs the network and returns ``SampleNLLLoss`` (checked
in ``uni2ts/model/moirai/forecast.py``). We call that function inside the chapter's training loop, so the windows,
validation, early stopping and the zero-shot guard are the chapter's and the loss is exactly uni2ts's.

Two settings come from uni2ts. The patch size is 32, Chapter 3's fix (``"auto"`` failed on the real checkpoint).
The learning rate for full fine-tuning is 1e-4: ``MoiraiFinetune``'s default is 1e-3 with a constant schedule,
ten times higher than ours; at 1e-3 the validation loss of our first trials rose after a few steps.

The network: a linear patch embedding (one input projection per patch size), six encoder-only transformer
layers (hidden size 384, any-variate attention with a learned variate bias, rotary positions, SwiGLU
feed-forward), and a projection to the parameters of a four-component mixture distribution. 13.8M weights.
"""
from __future__ import annotations

import numpy as np
import torch

from ..strategies import FamilySpec
from .base import FineTuneAdapter

PATCH = 32


class MoiraiFT(FineTuneAdapter):
    key = "moirai11"
    channel_independent = False          # Moirai reads the five metals of D3 as one multivariate group
    supports_mps = False
    family = FamilySpec(head=("param_proj",), blocks=tuple(f"encoder.layers.{i}" for i in range(6)),
                        lora_targets=("q_proj", "k_proj", "v_proj", "out_proj"))
    learning_rates = {"full": 1e-4, "partial": 1e-4, "lpft": 1e-4}
    train_context = 512

    def network(self):
        return self.zs._model

    def set_network(self, net):
        self.zs._model = net

    def loss(self, net, windows):
        from uni2ts.model.moirai import MoiraiForecast

        ctx = np.moveaxis(windows.context, 1, 2)            # (B, L, V)
        tgt = np.moveaxis(windows.target, 1, 2)             # (B, H, V)
        full = np.concatenate([ctx, tgt], axis=1)
        L, H, V = ctx.shape[1], tgt.shape[1], ctx.shape[2]
        observed = ~np.isnan(full)
        # left padding: the steps before the first observed value of every variate
        first = np.argmax(observed.any(axis=2), axis=1)
        is_pad = np.arange(full.shape[1])[None, :] < first[:, None]
        wrapper = MoiraiForecast(module=net, prediction_length=H, context_length=L, patch_size=PATCH,
                                 target_dim=V, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
                                 num_samples=1)
        dev = next(net.parameters()).device
        loss = wrapper._val_loss(PATCH,
                                 target=torch.as_tensor(np.nan_to_num(full), dtype=torch.float32, device=dev),
                                 observed_target=torch.as_tensor(observed, device=dev),
                                 is_pad=torch.as_tensor(is_pad, device=dev))
        return loss.mean()

    def capabilities(self) -> dict:
        return {"multivariate": True, "past_covariates": False, "future_covariates": False}
