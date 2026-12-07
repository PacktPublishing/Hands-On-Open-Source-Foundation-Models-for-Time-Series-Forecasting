# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Chronos-3 adapters (Amazon, ``chronos-forecasting>=3.0``, Apache-2.0), used by the bonus notebooks in
bonus/chronos3/. They run in their own environment (requirements/env-chronos3.txt), because the Chapter 3 models in
env-core keep chronos-forecasting 2.3.2.

API verified against chronos-forecasting 3.0.0 source (``chronos/chronos3/pipeline.py``):

* ``Chronos3Pipeline.predict_quantiles(inputs, prediction_length, quantile_levels, **predict_kwargs)`` returns
  ``(quantiles, mean)``: lists with one tensor per input, shaped ``(n_variates, H, Q)`` and ``(n_variates, H)``.
  ``mean`` is the median.
* Inputs are the dicts Chronos-2 takes, ``{"target", "past_covariates", "future_covariates"}``; every key in
  ``future_covariates`` must also be in ``past_covariates`` (its historical values).
* ``predict`` forecasts all items of a batch jointly by default (``cross_learning=True``): a forecast then depends on
  the other items in its batch. Our batches hold the rolling windows of one series, and a later window's context
  contains an earlier window's test values, so the adapter always sets ``cross_learning=False``: each item (its
  targets and covariates) is forecast on its own.
* ``predict_df``, the API the model card shows, turns on ``trend_differencing`` for daily or coarser data;
  ``predict_quantiles`` leaves it off. All our datasets are daily or monthly, so the adapter turns it on, as
  ``predict_df`` would. The other inference settings keep the library's defaults (symmetric averaging, context
  upsampling for histories of at most 1,024 steps, clipping at zero for non-negative series).
* The checkpoints forecast 103 quantile levels (0.001 to 0.999); the nine levels 0.1 to 0.9 are among them.
"""
from __future__ import annotations

import numpy as np

from .base import ForecastOutput
from .chronos import Chronos2, _device_map

# Hugging Face revisions (commit hashes) of the weights the stored results were computed with, checked 7 Dec 2026
REVISIONS = {
    "amazon/chronos-3-tiny": "2e83f1493447bff4ff28c9e810298afca3d52273",
    "amazon/chronos-3-mini": "5cb6b99d5bc3d8c2817dd54045e683835aba4746",
    "amazon/chronos-3-small": "807c03969daac1d7048aa2af2b7dadcee11d4747",
    "amazon/chronos-3-base": "82143e8cca0640097599f53020829e66423e1f20",
    "amazon/chronos-3-large": "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
}

# the inference settings every forecast in the bonus notebooks uses (see the module docstring)
SETTINGS = {"cross_learning": False, "trend_differencing": True}


class Chronos3(Chronos2):
    name = "Chronos-3 (small)"
    family = "Chronos"
    checkpoint = "amazon/chronos-3-small"      # 156M; tiny 25M, mini 46M, base 473M, large 1.5B
    license = "Apache-2.0"
    output = "quantiles"
    supports_multivariate = True
    supports_past_covariates = True
    supports_future_covariates = True
    max_context = 32768

    def _load(self):
        import torch
        from chronos import Chronos3Pipeline

        self._model = Chronos3Pipeline.from_pretrained(
            self.checkpoint, revision=self.kwargs.get("revision", REVISIONS.get(self.checkpoint)),
            device_map=_device_map(self.device),
            dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32)

    def _predict(self, batch, horizon, taus):
        inputs = [self._to_input(s, horizon) for s in batch]
        settings = {**SETTINGS, **{k: v for k, v in self.kwargs.items() if k in SETTINGS}}
        q_list, mean_list = self._model.predict_quantiles(
            inputs, prediction_length=horizon, quantile_levels=list(taus),
            batch_size=self.kwargs.get("batch_size", 128), **settings)
        outs = []
        for s, q, mu in zip(batch, q_list, mean_list):
            q = q.float().cpu().numpy()          # (V, H, Q)
            mu = mu.float().cpu().numpy()        # (V, H)
            Q = np.moveaxis(q, -1, 0)            # (Q, V, H)
            if not s.is_multivariate:
                Q, mu = Q[:, 0], mu[0]
            outs.append(ForecastOutput(s.item_id, mean=mu, quantiles=Q, taus=taus))
        return outs


class Chronos3Tiny(Chronos3):
    name = "Chronos-3 (tiny)"
    checkpoint = "amazon/chronos-3-tiny"       # 25M


class Chronos3Mini(Chronos3):
    name = "Chronos-3 (mini)"
    checkpoint = "amazon/chronos-3-mini"       # 46M


class Chronos3Base(Chronos3):
    name = "Chronos-3 (base)"
    checkpoint = "amazon/chronos-3-base"       # 473M; Amazon recommends a GPU, it also runs on a CPU


class Chronos3Large(Chronos3):
    name = "Chronos-3 (large)"
    checkpoint = "amazon/chronos-3-large"      # 1.5B; GPU only in practice (3 GB of weights)
