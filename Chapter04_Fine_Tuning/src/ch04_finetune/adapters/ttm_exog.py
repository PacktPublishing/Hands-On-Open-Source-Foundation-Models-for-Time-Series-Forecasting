# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""TTM-r2 fine-tuned with its exogenous channels: IBM's channel-mixing recipe on D2 and D4 (Notebook 11b).

The pretrained TTM reads one channel at a time (``decoder_mode="common_channel"``). ``granite-tsfm`` 0.3.10 lets
the same checkpoint load with more input channels and two kinds of mixing that the pretrained weights do not have
(``TinyTimeMixerConfig`` and ``modeling_tinytimemixer.py``, read for this module):

* ``decoder_mode="mix_channel"`` adds a channel-feature mixer to each of the decoder's two mixer layers, so the
  decoder sees the target's patches next to the covariates' patches (704 new weights for four channels);
* ``enable_forecast_channel_mixing=True`` with ``exogenous_channel_indices`` adds the forecast channel mixer
  (``ForecastChannelHeadMixer``) after the head: every forecast step is put next to the known future values of
  the exogenous channels around it (``fcm_context_length=1``: one step before and after) and the last context
  step (``fcm_prepend_past``), mixed by two small mixer layers (``fcm_mix_layers=2``), and a linear layer adds a
  correction to the head's forecast (``new_forecast = mlp(...) + base_forecast``).

In tsfm's terms D2's calendar terms and day length are *control* columns (known in the forecast period, so they
are the ``exogenous_channel_indices``), and D2's wavelet, NAO and AO series and D4's three drivers are
*conditional* columns (known only up to the forecast origin): they enter the backbone and the decoder's channel
mixing as extra input channels, and their future values are never passed. D4 has no known-future covariate, so it
uses the decoder's channel mixing only. TTM still forecasts one target per window: each metal of D4 is a window
of four channels (the metal and the three drivers), all metals sharing the weights.

**Zero initialisation.** ``get_model`` initialises the new layers at random (``MISSING ... newly initialized`` in
the load report), and a randomly initialised mixer moves the forecast away from the pretrained one before any
training (by 0.3 to 0.7 standard deviations of the context on random inputs). We set the last linear layer of
each new block to zero: the channel-feature mixers are residual blocks (``out = mlp(norm(x)) + x``) and the
forecast channel mixer adds its output to the head's forecast, so with those weights at zero the network computes
exactly the pretrained TTM's forecast (checked to 3e-7 on both branches). Training starts from the zero-shot
model, as LoRA does with its B matrix at zero, and the trainer's step-0 check (keep the zero-shot weights if no
step beats them on validation) works as for every other model.

Scaling and padding follow Chapter 3's TTM forecaster: the last 512 steps of every channel, left-padded with NaN
and masked, each channel standardised by its own context mean and standard deviation. The forecast channel mixer
needs the exogenous values for every step of the branch (48 or 96); beyond the requested horizon they are the
last known value repeated, in training, validation and test alike.

Strategies: ``zero_shot``; ``new_layers`` (only the zero-initialised mixing layers train); ``head`` (IBM's recipe:
backbone frozen, decoder, head and the new layers train) and ``full``.
"""
from __future__ import annotations

import contextlib
import copy

import numpy as np
import torch

from ch03_zeroshot.models.base import CannotForecast
from ch03_zeroshot.models.ibm import TTM, _regroup

from ..strategies import FamilySpec
from .base import pick_device
from .ttm import BRANCHES, TTMFT, branch_for

CONTEXT = 512
# the strategy only this adapter has (Notebook 11b adds it to the configuration it passes to the runner)
STRATEGIES = {"new_layers": {"kind": "added"}}


def freq_token(freq: str) -> int:
    """TTM's resolution token for a pandas frequency, as in Chapter 3 (unknown frequencies map to "oov")."""
    from tsfm_public.toolkit.time_series_preprocessor import DEFAULT_FREQUENCY_MAPPING as M

    return M.get(freq, M.get(freq.lower(), 0))


def zero_new_layers(net, new_names) -> list[str]:
    """Zero the output layer of every block the pretrained checkpoint lacks; returns the zeroed tensors."""
    done = []
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n in new_names and (".channel_feature_mixer.mlp.fc2." in n or n.startswith("head.fcm_block.mlp.")):
                p.zero_()
                done.append(n)
    return done


@contextlib.contextmanager
def _quiet_loading():
    """Silence Transformers' progress bars and load report while a branch is loaded."""
    from transformers.utils import logging as hf_logging

    level = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    try:
        yield
    finally:
        hf_logging.set_verbosity(level)
        hf_logging.enable_progress_bar()


def _standardise(X, F):
    """Per-sample, per-channel scaling by the context: X (N, C, L) with NaN padding, F (N, C, P) future values."""
    mu = np.nanmean(X, axis=2, keepdims=True)
    sd = np.nanstd(X, axis=2, keepdims=True) + 1e-8
    return np.nan_to_num((X - mu) / sd), (F - mu) / sd, mu, sd


def _pad_future(F, length):
    """Repeat the last column so the future block covers ``length`` steps (the branch's forecast length)."""
    if F.shape[-1] >= length:
        return F[..., :length]
    return np.concatenate([F, np.repeat(F[..., -1:], length - F.shape[-1], axis=-1)], axis=-1)


class _ExogPredictor(TTM):
    """Chapter 3's TTM forecaster, reading the target and its covariates with the installed exogenous networks."""

    supports_past_covariates = True
    supports_future_covariates = True

    def __init__(self, owner, **kw):
        super().__init__(**kw)
        self.owner = owner

    def _get(self, horizon):
        return self.owner.installed[branch_for(horizon)]

    def _predict(self, batch, horizon, taus):
        net = self._get(horizon)
        o = self.owner
        P = net.config.prediction_length
        X, F = [], []
        for s in batch:
            y = np.asarray(s.target, np.float32)
            if y.ndim != 1:
                raise CannotForecast("the exogenous TTM forecasts one target per window")
            T = len(y)
            known = (np.zeros((0, T + horizon), np.float32) if s.future_covariates is None
                     else np.asarray(s.future_covariates, np.float32)[:, :T + horizon])
            past = (np.zeros((0, T), np.float32) if s.past_covariates is None
                    else np.asarray(s.past_covariates, np.float32))
            if len(known) != o.n_known or len(past) != o.n_past:
                raise CannotForecast(f"expected {o.n_known} known-future and {o.n_past} past-only covariates, "
                                     f"got {len(known)} and {len(past)}")
            ctx = np.vstack([y[None, :], known[:, :T], past])[:, -CONTEXT:]          # (C, <=512)
            pad = CONTEXT - ctx.shape[1]
            ctx = np.concatenate([np.full((len(ctx), pad), np.nan, np.float32), ctx], axis=1)
            fut = np.zeros((len(ctx), horizon), np.float32)
            fut[1:1 + o.n_known] = known[:, T:T + horizon]
            X.append(ctx)
            F.append(_pad_future(fut, P))
        Xs, Fs, mu, sd = _standardise(np.stack(X), np.stack(F))
        Fs[:, 0] = 0.0                                    # the target's future is unknown: a dummy, never read
        Fs[:, 1 + o.n_known:] = 0.0                       # past-only channels: no future values are passed
        with torch.no_grad():
            out = o.forward(net, Xs, Fs, ~np.isnan(np.stack(X)), batch[0].freq)
        pred = out[:, :horizon].float().cpu().numpy() * sd[:, 0] + mu[:, 0]      # (N, H)
        return _regroup(batch, np.arange(len(batch)), None, pred, taus)


class TTMExogFT(TTMFT):
    key = "ttm_exog"
    train_context = CONTEXT
    # IBM's recipe rate (about 1e-3) for the head and for the new layers alone; 1e-4 for every weight, as in 04
    learning_rates = {**TTMFT.learning_rates, "added": 1e-3}

    def __init__(self, device=None, **kwargs):
        self.device = pick_device(device)
        if self.device == "mps" and not self.supports_mps:
            self.device = "cpu"
        self.zs = _ExogPredictor(self, device=self.device)
        self.zs.name = self.name = "TTM-r2 with exogenous mixing"
        self.nets, self.installed, self.current = {}, {}, None
        self.layout = None                                # (dataset, n_known, n_past) the networks are built for
        self.n_known = self.n_past = 0
        self.freq = None

    # -- loading: one exogenous network per branch, built for the dataset's channels -----------------
    def load(self):
        return self                                       # the networks depend on the dataset: see prepare()

    def prepare(self, plan):
        """Load both branches with the channels of ``plan`` (target, known-future, past-only) and zero the new
        layers. The runner calls it once it knows the dataset (it does nothing if the channels are unchanged)."""
        layout = (plan["dataset"], len(plan["known_future"]), len(plan["past_only"]))
        self.freq = plan["freq"]
        if layout == self.layout:
            return self
        self.n_known, self.n_past = layout[1], layout[2]
        self.nets, self.new_layers = {}, {}
        for b in BRANCHES:
            self.nets[b], self.new_layers[b] = self.fresh_network(b)
        prefixes = sorted({n.split(".channel_feature_mixer")[0] + ".channel_feature_mixer" if "channel_feature_mixer" in n
                           else "head.fcm_block" for n in self.new_layers[BRANCHES[0]]})
        self.family = FamilySpec(head=("head",), blocks=("backbone",), lora_targets=(),
                                 extra_trainable_with_head=("decoder",), added=tuple(prefixes))
        self.installed = dict(self.nets)
        self.layout = layout
        self.zs._model = "lazy"
        return self

    def fresh_network(self, branch: int, zero: bool = True):
        """A newly loaded exogenous network of one branch for the current channels, and the names of the weights
        the checkpoint does not have. ``zero=False`` keeps ``get_model``'s random initialisation of those weights."""
        from tsfm_public.toolkit.get_model import get_model

        kw = dict(num_input_channels=1 + self.n_known + self.n_past, decoder_mode="mix_channel",
                  prediction_channel_indices=[0])
        if self.n_known:
            kw.update(exogenous_channel_indices=list(range(1, 1 + self.n_known)), enable_forecast_channel_mixing=True,
                      fcm_context_length=1, fcm_use_mixer=True, fcm_mix_layers=2, fcm_prepend_past=True)
        with _quiet_loading():   # the load report lists the new weights as MISSING: expected, we count them below
            plain = get_model(self.zs.checkpoint, context_length=CONTEXT, prediction_length=branch).state_dict()
            net = get_model(self.zs.checkpoint, context_length=CONTEXT, prediction_length=branch, **kw)
        new = [n for n, _ in net.named_parameters() if n not in plain]
        if zero:
            zero_new_layers(net, set(new))
        return net.to(self.device).eval(), new

    def capabilities(self) -> dict:
        return {"multivariate": False, "past_covariates": True, "future_covariates": True}

    def clone(self, net):
        return copy.deepcopy(net)

    # -- data: one window per target, its covariates as extra channels ---------------------------------
    def _groups(self, plan):
        return [[t] + list(plan["known_future"]) + list(plan["past_only"]) for t in plan["targets"]]

    def training_arrays(self, frame, plan, prot):
        self.prepare(plan)
        cols = self._groups(plan)
        return ([frame[c].iloc[prot.train_lo:prot.train_hi].to_numpy(np.float32).T for c in cols],
                [c[0] for c in cols])

    def validation_arrays(self, frame, plan, prot):
        cols = self._groups(plan)
        return [frame[c].iloc[:prot.cut].to_numpy(np.float32).T for c in cols], [c[0] for c in cols]

    # -- the forward pass and the loss ----------------------------------------------------------------
    def forward(self, net, Xs, Fs, observed, freq):
        """Xs (N, C, 512) and Fs (N, C, P) standardised; returns the target's forecast (N, P) on that scale."""
        dev = next(net.parameters()).device
        kw = {"past_observed_mask": torch.tensor(np.moveaxis(observed, 1, 2), dtype=torch.float32, device=dev),
              "future_values": torch.tensor(np.moveaxis(np.nan_to_num(Fs), 1, 2), dtype=torch.float32, device=dev)}
        if getattr(net.config, "resolution_prefix_tuning", False):
            kw["freq_token"] = torch.full((len(Xs),), freq_token(freq), dtype=torch.long, device=dev)
        out = net(past_values=torch.tensor(np.moveaxis(Xs, 1, 2), dtype=torch.float32, device=dev), return_loss=False,
                  **kw)
        return out.prediction_outputs[..., 0]

    def loss(self, net, windows):
        P = net.config.prediction_length
        X = windows.context[:, :, -CONTEXT:].astype(np.float32)
        if X.shape[2] < CONTEXT:
            X = np.concatenate([np.full(X.shape[:2] + (CONTEXT - X.shape[2],), np.nan, np.float32), X], axis=2)
        Y = windows.target.astype(np.float32)                             # (B, C, H), H <= P
        F = np.zeros((len(X), X.shape[1], Y.shape[2]), np.float32)
        F[:, 1:1 + self.n_known] = Y[:, 1:1 + self.n_known]               # known-future values only
        Xs, Fs, mu, sd = _standardise(X, _pad_future(F, P))
        Fs[:, 0] = 0.0
        Fs[:, 1 + self.n_known:] = 0.0
        out = self.forward(net, Xs, Fs, ~np.isnan(X), self.freq)[:, :Y.shape[2]]
        target = torch.tensor((Y[:, 0] - mu[:, 0]) / sd[:, 0], device=out.device)
        mask = ~torch.isnan(target)
        return ((out - torch.nan_to_num(target)) ** 2 * mask).sum() / mask.sum().clamp(min=1)

    def native_fit(self, frame, manifest, plan, prot, cfg, strategy, mode="full", steps=None, log=print):
        self.prepare(plan)
        cfg = {**cfg, "strategies": {**STRATEGIES, **cfg["strategies"]}}
        return super().native_fit(frame, manifest, plan, prot, cfg, strategy, mode=mode, steps=steps, log=log)
