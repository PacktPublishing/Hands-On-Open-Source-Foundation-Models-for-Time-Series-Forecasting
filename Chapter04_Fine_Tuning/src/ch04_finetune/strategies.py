# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""What trains: the strategy menu of the chapter (plan Section 3) as functions on a PyTorch module.

Every strategy starts from the pretrained network and marks which parameters receive gradients, or wraps the
network with low-rank adapters. The model-specific part is a small ``FamilySpec``: which modules form the output
head, which form the repeated blocks (in forward order), and which linear layers LoRA adapts.

* ``none``    nothing trains (the zero-shot control).
* ``head``    only the output head (a linear probe when the head is linear).
* ``last_k``  the head and the last k blocks.
* ``bitfit``  only bias vectors and normalisation scales (Ben-Zaken et al., 2022).
* ``lora``    low-rank adapters on the attention projections and the output layer (Hu et al., 2022); with
              ``use_dora`` the weight-decomposed variant (Liu et al., 2024). Needs ``peft``.
* ``added``   only layers added to the pretrained network (``FamilySpec.added``; TTM's exogenous mixers).
* ``full``    every weight; ``l2sp`` adds a pull towards the pretrained weights (Li et al., 2018).
* ``lpft``    head first, then everything (Kumar et al., 2022); the trainer runs the two phases.

``wise_ft`` mixes pretrained and fine-tuned weights after training (Wortsman et al., 2022).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch

NORM_WORDS = ("norm", "layer_norm", "layernorm", "ln_")


@dataclass
class FamilySpec:
    head: tuple                       # name prefixes of the output head
    blocks: tuple                     # name prefixes of the repeated blocks, in forward order
    lora_targets: tuple               # module names (or name suffixes) LoRA adapts
    extra_trainable_with_head: tuple = field(default_factory=tuple)
    added: tuple = field(default_factory=tuple)   # layers the pretrained checkpoint lacks (TTM's exogenous mixers)


def count(module: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in module.parameters())
    train = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(train), "share_percent": round(100 * train / max(total, 1), 4)}


def _set(module, keep):
    for name, p in module.named_parameters():
        p.requires_grad_(bool(keep(name)))


def _in(name, prefixes):
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def apply_strategy(module: torch.nn.Module, spec: dict, family: FamilySpec):
    """Mark the trainable parameters of ``module`` for strategy ``spec`` (a dict from the config's ``strategies``).

    Returns (module, report). For LoRA the returned module is the ``peft`` wrapper; the caller merges it back
    (``merge_lora``) before forecasting.
    """
    kind = spec["kind"]
    if kind == "none":
        _set(module, lambda n: False)
    elif kind in ("full", "lpft"):
        _set(module, lambda n: True)
    elif kind == "head":
        _set(module, lambda n: _in(n, family.head) or _in(n, family.extra_trainable_with_head))
    elif kind == "added":
        _set(module, lambda n: _in(n, family.added))
    elif kind == "last_k":
        k = int(spec.get("k", 2))
        last = family.blocks[-k:]
        _set(module, lambda n: _in(n, family.head) or _in(n, last))
    elif kind == "bitfit":
        _set(module, lambda n: n.endswith(".bias") or any(w in n.lower() for w in NORM_WORDS))
    elif kind == "lora":
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as err:   # pragma: no cover
            raise ImportError("LoRA needs the peft package: pip install peft") from err
        cfg = LoraConfig(r=int(spec.get("r", 8)), lora_alpha=int(spec.get("alpha", 16)),
                         lora_dropout=float(spec.get("dropout", 0.0)), target_modules=list(family.lora_targets),
                         use_dora=bool(spec.get("use_dora", False)), bias="none")
        _ensure_input_embeddings(module)
        module = get_peft_model(module, cfg)
    else:
        raise ValueError(f"unknown strategy kind {kind!r}")
    return module, {"strategy": kind, **count(module)}


def _ensure_input_embeddings(module):
    """``peft`` asks a Transformers model for its input embeddings (to avoid adapting weights tied to them).
    Forecasting networks such as Chronos-Bolt embed patches with an MLP and do not implement the method, so we
    answer with an empty module: no LoRA target is tied to an embedding there."""
    try:
        module.get_input_embeddings()
    except (NotImplementedError, AttributeError):
        empty = torch.nn.Identity()
        module.get_input_embeddings = lambda: empty


def head_only(module: torch.nn.Module, family: FamilySpec):
    """Phase 1 of LP-FT."""
    _set(module, lambda n: _in(n, family.head) or _in(n, family.extra_trainable_with_head))


def merge_lora(module: torch.nn.Module) -> torch.nn.Module:
    """Fold LoRA updates into the base weights (W = W0 + (alpha/r) B A) and return the plain network."""
    if hasattr(module, "merge_and_unload"):
        return module.merge_and_unload()
    return module


def trainable_state(module: torch.nn.Module) -> dict:
    """Copies of the trainable tensors only (small for LoRA, BitFit and head-only)."""
    return {n: p.detach().clone() for n, p in module.named_parameters() if p.requires_grad}


def l2sp_penalty(module: torch.nn.Module, anchor: dict, alpha: float) -> torch.Tensor:
    """(alpha / 2) * sum over trainable weights of (theta - theta_0)^2 (Li et al., 2018)."""
    total = None
    for n, p in module.named_parameters():
        if p.requires_grad and n in anchor:
            d = (p - anchor[n].to(p.device)).pow(2).sum()
            total = d if total is None else total + d
    if total is None:
        return torch.zeros(())
    return 0.5 * alpha * total


def wise_ft(pretrained: dict, finetuned: dict, lam: float) -> dict:
    """theta(lam) = (1 - lam) theta_0 + lam theta_ft for every floating-point tensor (Wortsman et al., 2022)."""
    out = {}
    for k, v in finetuned.items():
        v0 = pretrained[k]
        out[k] = ((1 - lam) * v0.float() + lam * v.float()).to(v.dtype) if torch.is_floating_point(v) else v.clone()
    return out


def snapshot(module: torch.nn.Module) -> dict:
    """A CPU copy of the full state dict (for WiSE-FT and for restoring the pretrained weights)."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def clone(module):
    return copy.deepcopy(module)
