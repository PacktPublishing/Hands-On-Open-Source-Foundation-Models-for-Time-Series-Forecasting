# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""TimesFM-2.5 (Google, Apache-2.0) fine-tuned through Hugging Face Transformers.

Chapter 3 forecast TimesFM-2.5 with Google's ``timesfm`` package. That package has no training code, but the same
weights are published for Transformers (``google/timesfm-2.5-200m-transformers``), and
``TimesFm2_5ModelForPrediction.forward(past_values, future_values=...)`` returns a training loss (checked in
``transformers/models/timesfm2_5/modeling_timesfm2_5.py``, Transformers 5.20)::

    loss = MSE(median forecast, target) + mean over the nine quantiles of the pinball loss

both in the series' normalised space (each context is standardised by its own mean and standard deviation, the
"RevIN" step). That code pairs the quantile levels with the wrong output channels (see ``TimesFM25FT.loss``), so
we compute the same loss ourselves with the channels aligned. Google's own fine-tuning example for TimesFM-2.5 wraps this model with ``peft`` LoRA, and so do we;
our training loop, validation windows and early stopping are the chapter's. Forecasts come from the same
Transformers model, so the zero-shot control is rerun through it and compared with Chapter 3's stored forecasts.

The network: a residual-MLP patch embedding (32-step patches), 20 decoder-only transformer layers (hidden size
1,280, rotary positions, query and key normalisation), and two residual-MLP heads: one emits 128 steps of the mean
and nine quantiles, the other a long quantile spread. 231.3M weights.
"""
from __future__ import annotations

import numpy as np
import torch

from ch03_zeroshot.models.base import ForecastOutput

from ..strategies import FamilySpec
from .base import FineTuneAdapter, pick_device

CHECKPOINT = "google/timesfm-2.5-200m-transformers"
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_LAYERS = tuple(f"model.layers.{i}" for i in range(20))


class TimesFM25Predictor:
    """The Transformers model behind Chapter 3's forecasting interface (``predict(inputs, horizon, taus)``)."""

    name = "TimesFM-2.5"
    checkpoint = CHECKPOINT
    max_context = 16384
    supports_multivariate = False
    supports_past_covariates = False
    supports_future_covariates = False

    def __init__(self, device="cpu", batch_size=64):
        self.device, self.batch_size, self.net = device, batch_size, None

    def load(self):
        from transformers import TimesFm2_5ModelForPrediction

        self.net = TimesFm2_5ModelForPrediction.from_pretrained(CHECKPOINT).to(self.device).eval()
        return self

    def set_season_length(self, m):
        pass

    @torch.no_grad()
    def predict(self, inputs, horizon, taus=None):
        outs = []
        dev = next(self.net.parameters()).device
        for i in range(0, len(inputs), self.batch_size):
            batch = inputs[i:i + self.batch_size]
            series = [torch.as_tensor(np.asarray(s.target, np.float32)[~np.isnan(np.asarray(s.target, float))],
                                      device=dev) for s in batch]
            res = self.net(past_values=series, forecast_context_len=_padded_length(series))
            full = res.full_predictions.float().cpu().numpy()            # (B, 128, 10): mean, then 9 quantiles
            for s, f in zip(batch, full):
                q = f[:horizon, 1:].T                                     # (9, H)
                outs.append(ForecastOutput(s.item_id, mean=f[:horizon, 5], quantiles=q, taus=taus))
        return outs


class TimesFM25FT(FineTuneAdapter):
    key = "timesfm25"
    native_target = 128
    supports_mps = True
    family = FamilySpec(head=("output_projection_point", "output_projection_quantiles"), blocks=_LAYERS,
                        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"))
    # 231M weights and two passes per forecast (flip invariance): a smaller batch and a shorter training context
    # keep training within a few GB of memory on a CPU or a free Colab T4
    train_batch_size = 16
    train_context = 1024
    full_steps = 200

    def __init__(self, device=None, **kwargs):          # no Chapter 3 wrapper: the Transformers model forecasts
        self.device = pick_device(device)
        if self.device == "mps" and not self.supports_mps:
            self.device = "cpu"
        self.zs = TimesFM25Predictor(self.device)
        self.name = self.zs.name

    def network(self):
        return self.zs.net

    def set_network(self, net):
        self.zs.net = net

    def loss(self, net, windows):
        """The training loss of ``TimesFm2_5ModelForPrediction`` (MSE of the median plus the mean pinball loss of the
        nine quantiles, on the context-standardised scale), with each quantile level paired with its own output.

        Transformers 5.20 computes this loss inside ``forward(future_values=...)``, but its ``_quantile_loss`` takes
        the outputs other than the median (channels 0 to 4 and 6 to 9; channel 0 is the mean) and pairs them in
        order with the levels 0.1 to 0.9, so the mean is trained as the 10% quantile and the 10% to 40% quantiles
        as the 20% to 50% ones. We compute the same loss with channels 1 to 9 paired with 0.1 to 0.9.
        """
        dev = next(net.parameters()).device
        past = [torch.as_tensor(c[0][~np.isnan(c[0])], dtype=torch.float32, device=dev) for c in windows.context]
        tgt = torch.as_tensor(windows.target[:, 0, :], dtype=torch.float32, device=dev)
        H = tgt.shape[1]
        out = net(past_values=past, forecast_context_len=_padded_length(past)).full_predictions[:, :H, :]
        mu = torch.stack([p.mean() for p in past])[:, None]
        sd = torch.stack([p.std() for p in past])[:, None].clamp(min=1e-6)
        z = (out - mu[..., None]) / sd[..., None]            # (B, H, 10) on the standardised scale
        y = (tgt - mu) / sd
        obs = ~torch.isnan(y)
        y = torch.nan_to_num(y)
        n = obs.sum().clamp(min=1)
        mse = (((z[..., 5] - y) ** 2) * obs).sum() / n
        taus = torch.tensor(QUANTILES, device=dev)
        e = y[..., None] - z[..., 1:]                        # (B, H, 9)
        pin = torch.maximum(taus * e, (taus - 1) * e) * obs[..., None]
        return mse + pin.sum() / (n * len(QUANTILES))

    def capabilities(self) -> dict:
        return {"multivariate": False, "past_covariates": False, "future_covariates": False}


def _padded_length(series, patch=32):
    """The model pads every context to ``forecast_context_len`` (16,384 steps by default), which makes each call
    hundreds of times more expensive than needed; pad only to the longest context, rounded up to whole patches."""
    longest = max(int(t.shape[-1]) for t in series)
    return int(-(-longest // patch) * patch)
