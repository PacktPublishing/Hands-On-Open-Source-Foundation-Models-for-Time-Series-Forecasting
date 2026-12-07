# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Chronos-Bolt (Amazon, Apache-2.0): the model the energy desk deployed in Chapter 3.

``chronos-forecasting`` 2.3.2 has no ``fit`` for Chronos-Bolt, but the network's forward pass returns its training
loss when a target is passed (checked in ``chronos/chronos_bolt.py``)::

    out = ChronosBoltModelForForecasting(context=(B, L), target=(B, H))     # H <= 64
    out.loss   # 2 * pinball loss, averaged over the nine quantile levels, summed over the H steps,
               # averaged over the batch; context and target are scaled by the context's mean and
               # standard deviation first (instance normalisation), and NaN steps are masked

AutoGluon fine-tunes Chronos-Bolt with this loss, and so do we. The network is a T5 encoder-decoder (small: six
encoder and six decoder blocks, 47.7M parameters) between a residual-MLP patch embedding (16-step patches) and a
residual-MLP output head that emits 64 steps x 9 quantiles at once.
"""
from __future__ import annotations

import torch

from ..strategies import FamilySpec
from .base import FineTuneAdapter

_BLOCKS = tuple(f"encoder.block.{i}" for i in range(6)) + tuple(f"decoder.block.{i}" for i in range(6))


class ChronosBoltFT(FineTuneAdapter):
    key = "chronos-bolt"
    native_target = 64
    supports_mps = True
    # LoRA targets follow Chronos-2's default: every attention projection plus the head's output layer
    family = FamilySpec(head=("output_patch_embedding",), blocks=_BLOCKS,
                        lora_targets=("q", "k", "v", "o", "output_patch_embedding.output_layer"))

    def network(self):
        return self.zs._model.model

    def set_network(self, net):
        self.zs._model.model = net

    def loss(self, net, windows):
        dev = next(net.parameters()).device
        ctx = torch.as_tensor(windows.context[:, 0, :], dtype=torch.float32, device=dev)
        tgt = torch.as_tensor(windows.target[:, 0, :], dtype=torch.float32, device=dev)
        return net(context=ctx, target=tgt).loss
