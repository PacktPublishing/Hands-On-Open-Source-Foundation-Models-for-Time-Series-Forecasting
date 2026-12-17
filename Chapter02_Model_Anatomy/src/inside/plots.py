"""The book's chart style and the figures the Chapter 2 architecture notebooks share.

The colours and fonts match Chapter 3's notebooks: DejaVu Sans (it ships with matplotlib, so a Mac,
Linux and Colab draw the same letters), quiet axes and one fixed order of series colours.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, GREEN, YELLOW = PALETTE[:4]
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#f08a89", "#b5302f"])


def set_style():
    """Quiet axes, light grid, thin lines: the chart style used in every notebook of the book."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.4, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": True,
        "legend.facecolor": SURFACE, "legend.edgecolor": "none", "legend.framealpha": 0.85,
        "axes.prop_cycle": mpl.cycler(color=PALETTE), "figure.dpi": 110,
        "font.family": ["DejaVu Sans"], "font.sans-serif": ["DejaVu Sans"],
    })


def plot_window(ax, window, hours_shown: int = 240, show_future: bool = True):
    """The last ``hours_shown`` context hours and, in black, the hours the model must forecast."""
    past = window.context.iloc[-hours_shown:]
    ax.plot(past.index, past.to_numpy(), color=INK_2, lw=1.0, label="context (the model reads this)")
    if show_future:
        ax.plot(window.future.index, window.future.to_numpy(), color=INK, lw=1.4,
                label="next 96 hours (never shown to the model)")
    ax.axvline(window.origin, color="#999999", lw=0.8, ls="--")
    ax.set_ylabel("Oil temperature (°C)")
    ax.legend(loc="upper left", fontsize=8)
    return ax


def plot_patches(ax, values, patch_size: int, stride: int | None = None, max_patches: int | None = None,
                 label_every: int = 4):
    """A series cut into patches: alternating shades mark where one token ends and the next begins."""
    values = np.asarray(values, float)
    stride = stride or patch_size
    starts = list(range(0, len(values) - patch_size + 1, stride))
    if max_patches:
        starts = starts[-max_patches:]
    first = starts[0]
    x = np.arange(len(values))
    ax.plot(x[first:], values[first:], color=INK, lw=1.0)
    for i, s in enumerate(starts):
        ax.axvspan(s - 0.5, s + patch_size - 0.5, color=PALETTE[i % 2], alpha=0.10 if stride == patch_size else 0.05,
                   lw=0)
        if i % label_every == 0:
            ax.text(s + patch_size / 2, 1.0, str(i + 1), transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7, color=INK_2)
    ax.set_xlabel("hour in the context window")
    return ax


def plot_attention(ax, weights, title: str = "", xlabel: str = "key (token it reads)",
                   ylabel: str = "query (token being updated)", vmax: float | None = None, colorbar: bool = True,
                   tick_labels=None):
    """An attention map: row i holds how token i spreads its attention over the tokens it may read."""
    w = np.asarray(weights, float)
    image = ax.imshow(w, cmap=SEQUENTIAL, vmin=0, vmax=vmax if vmax is not None else w.max(), aspect="auto",
                      interpolation="nearest")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(False)
    if tick_labels is not None:
        ax.set_xticks(range(len(tick_labels)), tick_labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(tick_labels)), tick_labels, fontsize=7)
    if colorbar:
        plt.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="attention weight")
    return image


def plot_tokens(ax, tokens, title: str = "", max_dims: int = 64):
    """Token vectors as a heat map: one row per token, one column per coordinate (first ``max_dims``)."""
    t = np.asarray(tokens, float)[:, :max_dims]
    lim = np.nanpercentile(np.abs(t), 98) or 1.0
    image = ax.imshow(t, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    ax.set(title=title, xlabel=f"coordinate (first {t.shape[1]} of {np.asarray(tokens).shape[1]})", ylabel="token")
    ax.grid(False)
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    return image


def plot_fan(ax, window, quantiles: dict, median=None, hours_shown: int = 120, color: str = BLUE, label: str = ""):
    """A forecast fan: ``quantiles`` maps (low, high) level pairs to arrays over the horizon."""
    past = window.context.iloc[-hours_shown:]
    ax.plot(past.index, past.to_numpy(), color=INK_2, lw=1.0, label="context")
    ax.plot(window.future.index, window.future.to_numpy(), color=INK, lw=1.4, label="actual")
    idx = window.future.index[:len(next(iter(quantiles.values()))[0])]
    pairs = sorted(quantiles.items(), key=lambda kv: kv[0][1] - kv[0][0], reverse=True)
    for k, ((lo, hi), (a, b)) in enumerate(pairs):
        ax.fill_between(idx, a, b, color=color, alpha=0.18 + 0.14 * k, lw=0,
                        label=f"{int(round(lo * 100))}% to {int(round(hi * 100))}%")
    if median is not None:
        ax.plot(idx, median, color=color, lw=1.6, label=f"median {label}".strip())
    ax.axvline(window.origin, color="#999999", lw=0.8, ls="--")
    ax.set_ylabel("Oil temperature (°C)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    return ax


def pca2(x):
    """First two principal components of the rows of ``x`` (for drawing token clouds)."""
    x = np.asarray(x, float)
    x = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    explained = s ** 2 / np.sum(s ** 2)
    return x @ vt[:2].T, explained[:2]
