# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Lag-Llama (Rasul et al., 2024; Apache-2.0) fine-tuned with its own GluonTS estimator.

Lag-Llama is a small decoder-only transformer (2.4M weights, LLaMA-style blocks with rotary positions). Each token
is one time step described by its value at 84 lags (from 1 step back to about three years) and six calendar
features; the model outputs the parameters of a Student's t distribution for the next step, and forecasts by
sampling 100 paths one step at a time. Chapter 3 ran it with the official zero-shot recipe (context of 32 tokens,
linear RoPE scaling for longer horizons).

The repository's fine-tuning demo builds the same ``LagLlamaEstimator`` from the checkpoint and calls
``estimator.train(dataset)``: GluonTS cuts random windows from the training series, and a Lightning trainer
minimises the negative log-likelihood of the Student's t distribution. We follow the demo (learning rate 5e-4, no
augmentation) and add Chapter 3's validation windows as GluonTS ``validation_data``, so Lightning keeps the
checkpoint with the lowest validation loss and stops early. One epoch is 50 batches of 32 windows. The network
does not depend on the horizon (it forecasts one step at a time), so the fine-tuned weights serve every horizon.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time

import numpy as np

from .base import FineTuneAdapter


class LagLlamaFT(FineTuneAdapter):
    key = "lag-llama"
    native = True
    supports_mps = False
    lr = 5e-4

    def load(self):
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        self.zs.load()
        self.installed = None
        zs, owner = self.zs, self
        original = zs._predictor

        def predictor(horizon):                      # Chapter 3's predictor, with the installed weights
            pred = original(horizon)
            if owner.installed is not None:
                pred.prediction_net.load_state_dict(owner.installed)
            return pred

        zs._predictor = predictor
        return self

    def state(self):
        return self.installed

    def install(self, state):
        self.installed = state

    def network(self):
        import torch

        a = self.zs._args
        return torch.nn.Linear(1, 1) if a is None else _Count(self)

    def _dataset(self, frame, plan, lo, hi_list):
        import pandas as pd
        from gluonts.dataset.common import ListDataset

        freq = {"MS": "M"}.get(plan["freq"], plan["freq"])
        rows = []
        for hi in hi_list:
            lo_ = lo if lo is not None else 0
            for t in plan["targets"]:
                y = frame[t].iloc[lo_:hi].to_numpy(np.float32)
                rows.append({"start": pd.Period(frame.index[lo_], freq=freq), "target": y})
        return ListDataset(rows, freq=freq)

    def native_fit(self, frame, manifest, plan, prot, cfg, strategy, mode="full", steps=None, log=print):
        import lightning.pytorch as pl
        import torch
        from lag_llama.gluon.estimator import LagLlamaEstimator

        if strategy != "full":
            raise ValueError("Lag-Llama is fine-tuned with its own estimator: strategy 'full' only")
        t = cfg["trainer"]
        n_steps = int(steps if steps is not None else t["steps"][mode])
        per_epoch = min(50, n_steps)
        epochs = max(1, n_steps // per_epoch)
        a, C, H = self.zs._args, self.zs.context_length, int(prot.val_horizon)

        class Curve(pl.Callback):
            # Records the validation loss after every epoch and, as the chapter's own training loop does, the mean
            # training loss of the batches since the previous evaluation (None at the check before the first step).
            rows, batch_losses = [], []

            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                v = outputs.get("loss") if isinstance(outputs, dict) else outputs
                if v is not None:
                    Curve.batch_losses.append(float(v))

            def on_validation_epoch_end(self, trainer, module):
                v = trainer.callback_metrics.get("val_loss")
                if v is not None:
                    tl = float(np.mean(Curve.batch_losses)) if Curve.batch_losses else None
                    Curve.rows.append({"step": int(trainer.global_step), "train_loss": tl, "val_loss": float(v)})
                Curve.batch_losses = []

        Curve.rows, Curve.batch_losses = [], []
        torch.manual_seed(int(cfg["seed"]))
        np.random.seed(int(cfg["seed"]))
        est = LagLlamaEstimator(
            ckpt_path=self.zs.ckpt_path, prediction_length=H, context_length=C, input_size=a["input_size"],
            n_layer=a["n_layer"], n_embd_per_head=a["n_embd_per_head"], n_head=a["n_head"], scaling=a["scaling"],
            time_feat=a["time_feat"], rope_scaling={"type": "linear", "factor": max(1.0, (C + H) / a["context_length"])},
            batch_size=int(t["batch_size"]), num_batches_per_epoch=per_epoch, lr=self.lr, aug_prob=0.0,
            num_parallel_samples=self.zs.num_samples, device=torch.device(self.device),
            trainer_kwargs={"max_epochs": epochs, "accelerator": "cpu" if self.device == "cpu" else "auto",
                            "enable_progress_bar": False, "logger": False, "deterministic": False,
                            "callbacks": [Curve(), pl.callbacks.EarlyStopping("val_loss", patience=int(t["patience"]))]})
        train = self._dataset(frame, plan, prot.train_lo, [prot.train_hi])
        ends = [int(r["n_context"]) + int(r["n_test"]) for _, r in prot.val_rows.iterrows()]
        val = self._dataset(frame, plan, None, ends)
        log(f"  Lag-Llama estimator.train: {epochs} epochs of {per_epoch} batches, learning rate {self.lr:g}")
        t0 = time.time()
        root = tempfile.mkdtemp(prefix="lagllama_")         # Lightning's checkpoints, removed after training
        est.trainer_kwargs["default_root_dir"] = root
        try:
            out = est.train_model(train, validation_data=val, cache_data=True, shuffle_buffer_length=1000)
        finally:
            shutil.rmtree(root, ignore_errors=True)
        seconds = time.time() - t0
        net = out.trained_net
        state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        n = sum(p.numel() for p in net.parameters())
        vals = Curve.rows
        # Lightning's sanity check validates before the first step: with the chapter's few validation windows (one
        # batch) that is the zero-shot model's validation loss. GluonTS returns the checkpoint with the lowest
        # validation loss among the epoch ends, so the best step is chosen from those only.
        zs = vals[0]["val_loss"] if vals and vals[0]["step"] == 0 else None
        ends = [r for r in vals if r["step"] > 0]
        best = min(ends, key=lambda r: r["val_loss"]) if ends else {"step": 0, "val_loss": None}
        record = {"strategy": strategy, "spec": dict(cfg["strategies"][strategy]),
                  "parameters": {"total": int(n), "trainable": int(n), "share_percent": 100.0},
                  "train": {"val_loss_zero_shot": zs, "best_val_loss": best["val_loss"], "best_step": best["step"],
                            "steps_run": int(out.trainer.global_step), "seconds": round(seconds, 1),
                            "peak_mem_mb": None, "amp": "fp32", "curve": vals,
                            "route": "LagLlamaEstimator.train_model (GluonTS, Lightning)"}}
        return state, record

    def capabilities(self) -> dict:
        return {"multivariate": False, "past_covariates": False, "future_covariates": False}


class _Count:
    """Weight count of the Lag-Llama network without building a predictor."""

    def __init__(self, owner):
        self.owner = owner

    def parameters(self):
        import torch

        sd = torch.load(self.owner.zs.ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        return [v for v in sd.values() if hasattr(v, "numel")]
