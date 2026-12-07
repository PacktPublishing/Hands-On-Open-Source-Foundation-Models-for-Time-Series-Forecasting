# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""MOMENT-1 (Auton Lab, CMU; MIT licence): the model Chapter 3 had to leave out.

MOMENT (Goswami et al., 2024) is a T5 encoder pretrained to fill in masked patches of time series, not to
forecast. It reads exactly 512 steps (shorter contexts are left-padded and masked), cuts them into 64 patches of 8
steps, standardises each series (RevIN), and encodes the patches. To forecast, a task head is attached: a single
linear layer from the 64 x 512 patch embeddings to the H future values. That head is created fresh, so MOMENT
has no zero-shot forecast; the paper's forecasting protocol trains only this head on the target data (a linear
probe), and ``momentfm`` 0.1.4 builds it with ``MOMENTPipeline.from_pretrained(..., model_kwargs={"task_name":
"forecasting", "forecast_horizon": H, "freeze_encoder": True, "freeze_embedder": True})``.

A linear head forecasts one fixed horizon, so we train one head per horizon (five per dataset), each with the
chapter's loop: mean squared error on the standardised scale (each window divided by its context's mean and
standard deviation), the validation windows before the cut, early stopping. ``head`` is the linear probe;
``full`` also trains the encoder, at the small full-fine-tuning learning rate. Point forecasts only.
"""
from __future__ import annotations

import numpy as np
import torch

from ch03_zeroshot.models.base import ForecastOutput

from ..strategies import FamilySpec
from .base import FineTuneAdapter, pick_device

CHECKPOINT = "AutonLab/MOMENT-1-small"
L = 512


def _standardise(rows):
    """(N, 512) left-padded contexts, their observed mask, mean and standard deviation."""
    X = np.full((len(rows), L), np.nan, np.float32)
    for k, r in enumerate(rows):
        r = np.asarray(r, np.float32)[-L:]
        X[k, L - len(r):] = r
    obs = ~np.isnan(X)
    mu, sd = np.nanmean(X, 1, keepdims=True), np.nanstd(X, 1, keepdims=True) + 1e-8
    return np.nan_to_num((X - mu) / sd), obs, mu, sd


class MomentPredictor:
    name = "MOMENT-1 (small)"
    checkpoint = CHECKPOINT
    max_context = L
    supports_multivariate = False
    supports_past_covariates = False
    supports_future_covariates = False

    def __init__(self, owner, device="cpu", batch_size=64):
        self.owner, self.device, self.batch_size = owner, device, batch_size

    def load(self):
        return self

    def set_season_length(self, m):
        pass

    @torch.no_grad()
    def predict(self, inputs, horizon, taus=None):
        net = self.owner.installed[int(horizon)]
        net.eval()
        flat, owner = [], []
        cap = self.owner.context_cap or L
        for i, s in enumerate(inputs):
            y = np.asarray(s.target, np.float32)
            for r in ([y] if y.ndim == 1 else list(y)):
                flat.append(r[~np.isnan(r)][-cap:])
                owner.append(i)
        preds = []
        for i in range(0, len(flat), self.batch_size):
            Xs, obs, mu, sd = _standardise(flat[i:i + self.batch_size])
            out = net(x_enc=torch.tensor(Xs[:, None, :], device=self.device),
                      input_mask=torch.tensor(obs.astype(np.float32), device=self.device)).forecast[:, 0, :horizon]
            preds.append(out.float().cpu().numpy() * sd + mu)
        P, owner = np.concatenate(preds), np.array(owner)
        outs = []
        for i, s in enumerate(inputs):
            m = P[owner == i]
            outs.append(ForecastOutput(s.item_id, mean=m[0] if m.shape[0] == 1 else m, quantiles=None, taus=taus))
        return outs


class MomentFT(FineTuneAdapter):
    key = "moment"
    native = True          # one network (one linear head) per horizon, each trained with the chapter's loop
    guard = False          # there is no zero-shot model to fall back to
    has_zero_shot = False
    supports_mps = True
    train_context = L
    family = FamilySpec(head=("head",), blocks=tuple(f"encoder.block.{i}" for i in range(8)), lora_targets=("q", "v"))
    learning_rates = {"head": 1e-3, "full": 1e-5}

    def __init__(self, device=None, checkpoint=CHECKPOINT, **kwargs):
        self.device = pick_device(device)
        if self.device == "mps" and not self.supports_mps:
            self.device = "cpu"
        self.checkpoint = checkpoint
        self.zs = MomentPredictor(self, self.device)
        self.name = self.zs.name
        self.installed, self.current = {}, None
        # The head reads all 64 patch embeddings, so it only knows the patches it saw during training. With
        # fewer than 512 training rows (D3: 463 months) the first patches of every training window are padding,
        # and a longer context at forecast time would feed those weights values they never saw. Forecasts
        # therefore read at most as many rows as the training windows could hold.
        self.context_cap = None

    def load(self):
        return self                       # heads are created per horizon in native_fit

    def make(self, horizon: int):
        from momentfm import MOMENTPipeline

        torch.manual_seed(0)              # the fresh linear head starts from the same weights in every run
        net = MOMENTPipeline.from_pretrained(self.checkpoint, model_kwargs={
            "task_name": "forecasting", "forecast_horizon": int(horizon), "head_dropout": 0.1, "weight_decay": 0,
            "freeze_encoder": True, "freeze_embedder": True, "freeze_head": False})
        net.init()
        return net.to(self.device).eval()

    def state(self):
        return dict(self.installed)

    def install(self, nets):
        self.installed = dict(nets)

    def network(self):
        return self._fresh

    def target_length(self, prot) -> int:
        return int(self.current)

    def loss(self, net, windows):
        dev = next(net.parameters()).device
        Xs, obs, mu, sd = _standardise([c[0][~np.isnan(c[0])] for c in windows.context])
        Y = (windows.target[:, 0, :] - mu) / sd
        out = net(x_enc=torch.tensor(Xs[:, None, :], device=dev),
                  input_mask=torch.tensor(obs.astype(np.float32), device=dev)).forecast[:, 0, :]
        n = min(out.shape[1], Y.shape[1])   # a validation window may be shorter than the head's horizon
        target = torch.tensor(Y[:, :n], dtype=torch.float32, device=dev)
        mask = ~torch.isnan(target)
        return ((out[:, :n] - torch.nan_to_num(target)) ** 2 * mask).sum() / mask.sum().clamp(min=1)

    def native_fit(self, frame, manifest, plan, prot, cfg, strategy, mode="full", steps=None, log=print):
        from ..runner import fine_tune

        nets, records = {}, {}
        self.context_cap = int(min(L, prot.n_train))
        for h in sorted(int(x) for x in manifest["horizon"].unique()):
            self.current, self._fresh = h, self.make(h)
            log(f"  MOMENT head for H = {h}")
            nets[h], records[h] = fine_tune(self, frame, manifest, plan, prot, cfg, strategy, mode=mode, steps=steps,
                                            log=log)
        self.current = self._fresh = None
        first = records[min(records)]
        total = first["parameters"]["total"]
        record = {"strategy": strategy, "spec": first["spec"], "forecast_context_cap": self.context_cap,
                  "parameters": {"total": total, "trainable": first["parameters"]["trainable"],
                                 "share_percent": first["parameters"]["share_percent"],
                                 "note": "per horizon; " + ("the frozen encoder is shared" if strategy == "head" else
                                                            "each horizon trains its own copy of the whole network")},
                  "train": {**first["train"], "seconds": round(sum(r["train"]["seconds"] for r in records.values()), 1),
                            "horizons": {str(h): r["train"] for h, r in records.items()}}}
        return nets, record

    def capabilities(self) -> dict:
        return {"multivariate": False, "past_covariates": False, "future_covariates": False}
