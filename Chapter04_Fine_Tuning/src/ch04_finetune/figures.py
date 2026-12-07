# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Figures that show what each fine-tuning strategy trains inside a model."""
from __future__ import annotations

import copy
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd


def _group(name: str, family, groups=None) -> str:
    """The component a parameter belongs to: one of the model's blocks, its head, or its input layers."""
    if groups:
        for label, pats in groups:
            if any(p in name for p in pats):
                return label
        return "other"
    for b in family.blocks:
        if f"{b}." in name or name.startswith(f"{b}."):
            parts = b.split(".")
            if not parts[-1].isdigit():
                return parts[0]
            kind = "enc" if "encoder" in b else ("dec" if "decoder" in b else "layer")
            return f"{kind} {int(parts[-1]) + 1}"
    if any(name.startswith(h + ".") or f".{h}." in name or name.startswith(h) for h in family.head):
        return "head"
    if any(name.startswith(h + ".") or f".{h}." in name for h in getattr(family, "extra_trainable_with_head", ())):
        return "decoder"
    return "input and other"


def trainable_map(adapter, cfg, strategies, groups=None) -> pd.DataFrame:
    """Share of the weights of each component that each strategy trains (percent), computed on copies of the
    pretrained network with the chapter's own ``apply_strategy`` (LoRA counts its adapter weights)."""
    from .strategies import apply_strategy, head_only

    base = adapter.network()
    order, total = [], {}
    for n, p in base.named_parameters():
        g = _group(n, adapter.family, groups)
        if g not in total:
            order.append(g)
            total[g] = 0
        total[g] += p.numel()
    rows = {}
    for s in strategies:
        spec = dict(cfg["strategies"][s])
        net = adapter.clone(base) if hasattr(adapter, "clone") else copy.deepcopy(base)
        if spec["kind"] == "lpft":
            head_only(net, adapter.family)
        elif spec["kind"] != "none":
            net, _ = apply_strategy(net, spec, adapter.family)
        else:
            for p in net.parameters():
                p.requires_grad_(False)
        tr = dict.fromkeys(order, 0)
        for n, p in net.named_parameters():
            if p.requires_grad:
                clean = re.sub(r"(base_model\.model\.|\.base_layer|\.lora_[AB]\.default|\.lora_magnitude_vector\.default)", "", n)
                g = _group(clean, adapter.family, groups)
                tr[g if g in tr else order[-1]] += p.numel()
        rows[s] = {g: 100 * tr[g] / total[g] for g in order}
        del net
    if groups:                            # columns in the order the caller listed the parts (input to output)
        order = [g for g, _ in groups if g in total] + [g for g in order if g not in dict(groups)]
    out = pd.DataFrame(rows).T[order]
    out.attrs["weights"] = {g: total[g] for g in order}
    return out


def plot_trainable_map(table: pd.DataFrame, names=None, title="", path=None):
    """Heat map: rows = strategies, columns = components (input to output), cell = percent of weights trained."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    names = names or {}
    vals = table.to_numpy(float)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.55 * table.shape[1] + 2.5), 0.45 * table.shape[0] + 1.6))
    shown = np.where(vals > 0, vals, np.nan)
    im = ax.imshow(shown, cmap="Blues", norm=LogNorm(vmin=0.01, vmax=100), aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            txt = "0" if v == 0 else (f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v >= 0.1 else f"{v:.2f}"))
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if v > 30 else "#333333")
    ax.set_xticks(range(table.shape[1]))
    w = table.attrs.get("weights", {})
    wrap = lambda c: textwrap.fill(c, 12)                  # long component names on two lines, never overlapping
    size = lambda n: (f"{n / 1e6:.1f}M" if n >= 1e5 else f"{n / 1e3:.0f}k" if n >= 1e4 else
                      f"{n / 1e3:.1f}k" if n >= 1e3 else f"{n:,}")
    ax.set_xticklabels([f"{wrap(c)}\n{size(w[c])}" if c in w else wrap(c) for c in table.columns], fontsize=7,
                       rotation=0)
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels([names.get(s, s) for s in table.index], fontsize=8)
    ax.set_xlabel("component of the network, from input to output (weights in each)", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_ticks([0.01, 0.1, 1, 10, 100])
    cb.set_ticklabels(["0.01", "0.1", "1", "10", "100"], fontsize=7)
    cb.set_label("% of the part that trains", fontsize=7)    # log scale: a cell left white trains nothing
    ax.grid(False)
    ax.set_title(title or "What each strategy trains", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(Path(path).with_suffix(".png"), dpi=200)
        fig.savefig(Path(path).with_suffix(".pdf"))
        table.round(4).to_csv(Path(str(path) + "_source.csv"))
    return fig
