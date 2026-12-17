"""Figure 2.2: selected milestones in time series foundation models, as a horizontal timeline.

Dates are arXiv v1 submissions, except for the public Chronos-Bolt release (November 2024).
Each model name in the vector PDF links to its primary source (SOURCES below).
Run from the chapter folder: python src/model_timeline.py --out runs/timeline
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from book_style import SERIES, INK, INK_2, GRID

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = SERIES[0], SERIES[1]
CARD = "#f3f6fa"
W, H = 396, 120

EVENTS = [  # (date, name, what it introduced, highlight)
    ("Nov 2022", "PatchTST", "windows become\ntokens (precursor)", False),
    ("Oct 2023", "Lag-Llama", "lagged values feed\na Student-t head", False),
    ("Oct 2023", "TimesFM", "a patch decoder\nwrites a block", False),
    ("Jan 2024", "TTM", "Tiny Time Mixers:\nMLPs, no attention", False),
    ("Feb 2024", "Moirai", "attention across\nvariables", False),
    ("Mar 2024", "Chronos", "a language model\nsamples value tokens", True),
    ("Nov 2024", "Chronos-Bolt", "patches in, nine\nquantiles out", False),
    ("May 2025", "TiRex", "an xLSTM carries\na state forward", False),
    ("Oct 2025", "Chronos-2", "group attention\nadds covariates", False),
]




def arxiv(paper):
    return "https://arxiv.org/abs/" + paper + "v1"


SOURCES = {
    "PatchTST": arxiv("2211.14730"), "Lag-Llama": arxiv("2310.08278"), "TimesFM": arxiv("2310.10688"),
    "TTM": arxiv("2401.03955"), "Moirai": arxiv("2402.02592"), "Chronos": arxiv("2403.07815"),
    "Chronos-Bolt": "https://github.com/amazon-science/chronos-forecasting#-news",
    "TiRex": arxiv("2505.23719"), "Chronos-2": arxiv("2510.15821"),
}


def main(out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    axis_y = H / 2
    cw, chh = 76, 38
    xs = [cw / 2 + 1 + i * (W - cw - 2) / 8 for i in range(9)]
    ax.plot([6, W - 6], [axis_y, axis_y], color=INK_2, lw=0.8, zorder=1)
    for i, ((date, name, what, hot), x) in enumerate(zip(EVENTS, xs)):
        above = i % 2 == 0
        top = axis_y - 22 - chh if above else axis_y + 22
        left = min(max(x - cw / 2, 1), W - cw - 1)
        edge = ORANGE if hot else "#d6dde6"
        ax.add_patch(FancyBboxPatch((left, top), cw, chh, boxstyle="round,pad=0,rounding_size=4",
                                    facecolor="#fdf1ea" if hot else CARD, edgecolor=edge, lw=0.6, zorder=2))
        ax.text(left + 5, top + 9, name, url=SOURCES[name], fontsize=7.2, fontweight="bold", color=INK, va="center", zorder=3)
        ax.text(left + 5, top + 24.5, what, fontsize=6.2, color=INK_2, va="center", linespacing=1.15, zorder=3)
        y0, y1 = (top + chh, axis_y - 3) if above else (axis_y + 3, top)
        ax.plot([x, x], [y0, y1], color=INK_2, lw=0.5, zorder=1)
        ax.add_patch(Circle((x, axis_y), 2.6, facecolor=ORANGE if hot else BLUE, edgecolor="white", lw=0.6,
                            zorder=3))
        ax.text(x, axis_y + (-7 if not above else 7.5), date, fontsize=5.9, color=INK_2,
                ha="center", va="center", zorder=3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "model_timeline.pdf")
    fig.savefig(out / "model_timeline.png", dpi=300)
    print("saved", out / "model_timeline.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/timeline")
    main(parser.parse_args().out)
