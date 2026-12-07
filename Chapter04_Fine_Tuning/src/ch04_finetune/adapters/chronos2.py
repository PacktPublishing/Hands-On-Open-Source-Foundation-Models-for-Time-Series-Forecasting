# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Chronos-2 (Amazon, Apache-2.0) through its own fine-tuning API.

``chronos-forecasting`` 2.3.2 ships ``Chronos2Pipeline.fit`` (checked in ``chronos/chronos2/pipeline.py``)::

    new_pipeline = pipeline.fit(inputs, prediction_length, validation_inputs=..., finetune_mode="full" | "lora",
                                lora_config=None, context_length=..., learning_rate=1e-6, num_steps=1000,
                                batch_size=256, min_past=..., callbacks=[...], **training_arguments)

``inputs`` takes the same dictionaries as ``predict``: ``target`` (T,) or (V, T), ``past_covariates`` {name: (T,)}
and, for known-future covariates, ``future_covariates`` {name: None} during training (the dataset slices their
future values from the history). The training loss is Chronos-2's quantile loss; with ``validation_inputs`` the
Hugging Face ``Trainer`` evaluates every ``eval_steps`` and keeps the best checkpoint. LoRA's default configuration
is r = 8, alpha = 16 on the self-attention projections and the output layer.

We call ``fit`` as Amazon intends, with three choices of ours: Chapter 3's validation windows as
``validation_inputs`` (so ``prediction_length`` is the validation horizon: 30 days or 12 months), evaluation every
25 steps with early stopping after four evaluations without improvement, and the batch size and number of steps
of the chapter's budget.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import torch

from ..strategies import FamilySpec, count
from .base import FineTuneAdapter

LR = {"full": 1e-6, "lora": 1e-5}         # the values Chronos-2's documentation recommends


class Chronos2FT(FineTuneAdapter):
    key = "chronos2"
    native = True                         # trained by the library's own fit, not by our loop
    supports_mps = False
    family = FamilySpec(head=("output_patch_embedding",), blocks=(), lora_targets=())
    # Chronos-2's recipe trains for 1,000 steps with batches of 256 on a GPU. On a CPU we keep the chapter's budget
    # affordable: 200 steps, batches of 16 windows, contexts of at most 512 rows (the forecasts still read the
    # full Chapter 3 context)
    full_steps = 200
    train_batch_size = 16
    train_context = 512

    # -- the pipeline is the state that fine-tuning replaces ---------------------------------
    def network(self):
        return self.zs._model.model

    def state(self):
        return self.zs._model

    def install(self, pipeline):
        self.zs._model = pipeline

    # -- inputs ------------------------------------------------------------------------------
    def _dict(self, frame, plan, lo, hi, known_future_values=False):
        """One fit input over rows [lo, hi): target (T,) or (V, T) and the covariates the plan keeps."""
        groups = [plan["targets"]] if plan["joint"] else [[t] for t in plan["targets"]]
        out = []
        for g in groups:
            y = frame[g].iloc[lo:hi].to_numpy(np.float32).T
            d = {"target": y[0] if len(g) == 1 else y}
            covs = plan["past_only"] + plan["known_future"]
            if covs:
                d["past_covariates"] = {c: frame[c].iloc[lo:hi].to_numpy(np.float32) for c in covs}
            if plan["known_future"]:
                d["future_covariates"] = {c: None for c in plan["known_future"]}
            out.append(d)
        return out

    def fit_inputs(self, frame, plan, prot):
        return self._dict(frame, plan, prot.train_lo, prot.train_hi)

    def validation_inputs(self, frame, plan, prot, context):
        out = []
        for _, r in prot.val_rows.iterrows():
            end = int(r["n_context"]) + int(r["n_test"])
            out += self._dict(frame, plan, max(0, int(r["n_context"]) - context), end)
        return out

    # -- fine-tuning ---------------------------------------------------------------------------
    def native_fit(self, frame, manifest, plan, prot, cfg, strategy, mode="full", steps=None, log=print, out_dir=None):
        from transformers import EarlyStoppingCallback, TrainerCallback

        spec = dict(cfg["strategies"][strategy])
        kind = spec["kind"]
        if kind not in ("full", "lora"):
            raise ValueError(f"Chronos-2's fit offers full and LoRA fine-tuning, not {strategy!r}")
        t = cfg["trainer"]
        n_steps = int(steps if steps is not None else t["steps"][mode])
        every = int(t["eval_every"][mode])
        context = int(min(prot.train_context, self.train_context))
        base = self.zs._model

        class Curve(TrainerCallback):
            def __init__(self):
                self.rows = []

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "eval_loss" in logs:
                    self.rows.append({"step": int(state.global_step), "val_loss": float(logs["eval_loss"])})
                elif logs and "loss" in logs:
                    self.rows.append({"step": int(state.global_step), "train_loss": float(logs["loss"])})

        curve = Curve()
        out_dir = Path(out_dir or Path("checkpoints") / f"chronos2_{strategy}_{prot.dataset}")
        lora = None
        if kind == "lora":
            lora = {"r": int(spec.get("r", 8)), "lora_alpha": int(spec.get("alpha", 16)),
                    "target_modules": ["self_attention.q", "self_attention.v", "self_attention.k",
                                       "self_attention.o", "output_patch_embedding.output_layer"],
                    "use_dora": bool(spec.get("use_dora", False))}
        log(f"  Chronos-2 fit: {kind}, {n_steps} steps, learning rate {LR[kind]:g}, evaluated every {every} steps")
        t0 = time.time()
        new = base.fit(self.fit_inputs(frame, plan, prot), prediction_length=int(prot.val_horizon),
                       validation_inputs=self.validation_inputs(frame, plan, prot, context),
                       finetune_mode=kind, lora_config=lora, context_length=context,
                       learning_rate=float(spec.get("lr", LR[kind])), num_steps=n_steps,
                       batch_size=int(self.train_batch_size), min_past=int(min(prot.min_past, context)),
                       output_dir=out_dir,
                       callbacks=[curve, EarlyStoppingCallback(early_stopping_patience=int(t["patience"]))],
                       remove_printer_callback=True, eval_steps=every, save_steps=every, logging_steps=every,
                       disable_tqdm=True, seed=int(cfg["seed"]), warmup_steps=int(float(t["warmup_frac"]) * n_steps),
                       lr_scheduler_type="cosine", max_grad_norm=float(t["grad_clip"]))
        seconds = time.time() - t0
        shutil.rmtree(out_dir, ignore_errors=True)      # the checkpoints are only needed during training
        net = new.model
        n_total = count(base.model)["total"]
        n_train = n_total
        if hasattr(net, "get_nb_trainable_parameters"):            # LoRA: count the adapters, then merge them
            n_train = int(net.get_nb_trainable_parameters()[0])
            new.model = net = net.merge_and_unload()
        net.eval()
        vals = [r for r in curve.rows if "val_loss" in r]
        best = min(vals, key=lambda r: r["val_loss"]) if vals else {"step": 0, "val_loss": None}
        train = {"val_loss_zero_shot": None, "best_val_loss": best["val_loss"], "best_step": best["step"],
                 "steps_run": max([r["step"] for r in curve.rows], default=0), "seconds": round(seconds, 1),
                 "peak_mem_mb": None, "amp": "bf16" if (self.device.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8) else "fp32",
                 "curve": _merge_curve(curve.rows), "route": "Chronos2Pipeline.fit"}
        return new, {"strategy": strategy, "spec": spec,
                     "parameters": {"total": n_total, "trainable": n_train,
                                    "share_percent": round(100 * n_train / n_total, 4)},
                     "train": train}


def _merge_curve(rows):
    by = {}
    for r in rows:
        by.setdefault(r["step"], {"step": r["step"]}).update(r)
    return [by[k] for k in sorted(by)]
