# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""One training loop for every model without an official one (and the same rules for those with one).

* AdamW on the trainable parameters only, linear warm-up then cosine decay to 10% of the peak learning rate,
  gradient clipping.
* float32 on every device by default, as in the stored runs (float16 overflows in some of these models, such as
  the T5 layers of Chronos-Bolt). With ``precision: auto`` in the config, a CUDA GPU trains in mixed precision:
  bfloat16 where the GPU supports it, float16 with a gradient scaler otherwise (a T4).
* The validation loss is measured before the first step (the zero-shot model) and every ``eval_every`` steps; the
  best weights are kept and restored at the end, and training stops after ``patience`` evaluations without
  improvement. If no step beats the zero-shot validation loss, the zero-shot weights are what comes back: a
  fine-tune that does not help on validation is never deployed.
* ``keep_start=False`` drops that fallback for illustration (Notebook 14): the best *trained* step comes back,
  even when it is worse on validation than the zero-shot model. Deployed runs never use it.
* Seeded: the same machine and versions give the same weights.
"""
from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .strategies import l2sp_penalty, trainable_state


@dataclass
class TrainConfig:
    steps: int
    batch_size: int
    lr: float
    eval_every: int
    patience: int = 4
    weight_decay: float = 0.0
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    l2sp: float = 0.0
    precision: str = "fp32"     # "fp32" everywhere, or "auto": mixed precision on a CUDA GPU
    keep_start: bool = True     # False: the best trained step wins even if step 0 (zero-shot) was better


@dataclass
class TrainResult:
    val_loss_zero_shot: float
    best_val_loss: float
    best_step: int
    steps_run: int
    stopped_early: bool
    seconds: float
    peak_mem_mb: float | None
    amp: str
    curve: list = field(default_factory=list)   # dicts: step, train_loss, val_loss, lr

    @property
    def improved(self) -> bool:
        return self.best_step > 0

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items()}


def amp_setting(device: str, precision: str = "fp32"):
    """(autocast context factory, GradScaler or None, label)."""
    if precision == "auto" and device.startswith("cuda") and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return (lambda: torch.autocast("cuda", dtype=torch.bfloat16)), None, "bf16"
        return (lambda: torch.autocast("cuda", dtype=torch.float16)), torch.amp.GradScaler("cuda"), "fp16"
    return contextlib.nullcontext, None, "fp32"


def _schedule(opt, steps, warmup_frac):
    warm = max(1, int(round(warmup_frac * steps)))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


@torch.no_grad()
def evaluate(adapter, net, windows, batch_size=64) -> float:
    """Mean native loss of the network on fixed windows (weighted by window count)."""
    net.eval()
    total, n = 0.0, 0
    for i in range(0, len(windows), batch_size):
        part = type(windows)(windows.context[i:i + batch_size], windows.target[i:i + batch_size],
                             windows.series[i:i + batch_size])
        loss = adapter.loss(net, part)
        total += float(loss) * len(part)
        n += len(part)
    return total / max(n, 1)


def train(adapter, net, sampler, val_windows, cfg: TrainConfig, anchor: dict | None = None,
          log=print) -> TrainResult:
    """Fine-tune ``net`` (its trainable parameters) with ``adapter.loss`` on windows drawn from ``sampler``."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = adapter.device
    cuda = device.startswith("cuda") and torch.cuda.is_available()
    params = [p for p in net.parameters() if p.requires_grad]
    autocast, scaler, amp = amp_setting(device, cfg.precision)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    from ch03_zeroshot.models.base import _PeakRSS   # Chapter 3's CPU peak-memory sampler

    t0 = time.perf_counter()
    with _PeakRSS() as mem:
        val0 = evaluate(adapter, net, val_windows)
        best_val, best_step, best_state = (val0 if cfg.keep_start else math.inf), 0, trainable_state(net)
        curve = [{"step": 0, "train_loss": None, "val_loss": val0, "lr": 0.0}]
        steps_run, bad, stopped = 0, 0, False
        if params and cfg.steps > 0:
            opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
            sched = _schedule(opt, cfg.steps, cfg.warmup_frac)
            running, k = 0.0, 0
            for step in range(1, cfg.steps + 1):
                net.train()
                batch = sampler.sample(cfg.batch_size)
                with autocast():
                    loss = adapter.loss(net, batch)
                    if cfg.l2sp and anchor is not None:
                        loss = loss + l2sp_penalty(net, anchor, cfg.l2sp).to(loss.device)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                running += float(loss.detach())
                k += 1
                steps_run = step
                if step % cfg.eval_every == 0 or step == cfg.steps:
                    v = evaluate(adapter, net, val_windows)
                    curve.append({"step": step, "train_loss": running / k, "val_loss": v,
                                  "lr": float(sched.get_last_lr()[0])})
                    running, k = 0.0, 0
                    if v < best_val - 1e-6:
                        best_val, best_step, best_state, bad = v, step, trainable_state(net), 0
                    else:
                        bad += 1
                    if log:
                        log(f"    step {step:>4}: train {curve[-1]['train_loss']:.4f}  validation {v:.4f}"
                            f"{'  (best)' if best_step == step else ''}")
                    if bad >= cfg.patience:
                        stopped = True
                        break
        # restore the best trainable weights (the zero-shot ones if no step improved)
        with torch.no_grad():
            named = dict(net.named_parameters())
            for n, v in best_state.items():
                named[n].copy_(v)
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else (
        None if mem.peak_increase is None else mem.peak_increase / 2**20)
    net.eval()
    if not math.isfinite(best_val):        # keep_start=False and no step was run: the starting weights
        best_val = val0
    return TrainResult(val_loss_zero_shot=val0, best_val_loss=best_val, best_step=best_step, steps_run=steps_run,
                       stopped_early=stopped, seconds=round(seconds, 1),
                       peak_mem_mb=None if peak is None else round(peak, 1), amp=amp, curve=curve)
