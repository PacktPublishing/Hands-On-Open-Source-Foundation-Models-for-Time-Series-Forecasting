"""Figure 2.7: redraw Chronos-T5-Small's encoder attention from results/chronos/attention.npz (no model needed).

Run from the chapter folder: python src/attention_figure.py --out runs/attention
src/chronos_lab.py calls draw() to plot the weights of a fresh run.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from book_style import RC

ROOT = Path(__file__).resolve().parents[1]
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def plot_attention(out, results=ROOT / "results"):
    with np.load(Path(results) / "chronos/attention.npz") as saved:
        selected, layers = saved["weights"], saved["layers_zero_based"]
    draw(selected, layers, out)


def draw(selected, layers, out):
    """Plot the first head of the selected encoder blocks; every row of weights must sum to one."""
    out = Path(out)
    np.testing.assert_allclose(selected.sum(-1), 1, rtol=0, atol=2e-5)
    with plt.rc_context(dict(RC, **{"axes.spines.right": True, "axes.spines.top": True})):
        fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), layout="constrained")
        for ax, matrix, layer in zip(axes, selected, layers):
            im = ax.imshow(matrix, origin="upper", cmap=SEQUENTIAL, interpolation="nearest",
                           norm=PowerNorm(gamma=.35, vmin=0, vmax=1), rasterized=True)
            ax.set_title(f"Encoder block {int(layer) + 1}, head 1", loc="left", fontsize=7.5)
            ticks = [0, 32, 64, 96, 128]
            ax.set_xticks(ticks, ["0", "32", "64", "96", "EOS"])
            ax.set_yticks(ticks, ["0", "32", "64", "96", "EOS"])
            ax.set_xlabel("Key position (hour of the context)")
        axes[0].set_ylabel("Query position")
        bar = fig.colorbar(im, ax=axes, shrink=.8, pad=.02, ticks=[0, .01, .1, .5, 1])
        bar.ax.set_yticklabels(["0", ".01", ".1", ".5", "1"])
        bar.set_label("Attention weight")
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"encoder_attention.{ext}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/attention")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    plot_attention(args.out, args.results)
