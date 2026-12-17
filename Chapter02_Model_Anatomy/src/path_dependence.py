"""Figure 2.6: two arrangements of the saved Chronos-T5-Small forecast paths.

Run from the chapter folder: python src/path_dependence.py --out runs/paths
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from book_style import RC, SERIES, INK, INK_2 as GREY, GRID, BLUE_LIGHT
TEAL, RUST = SERIES[0], SERIES[1]


def first_crossing_probability(paths, threshold):
    """Fraction of paths with at least one exceedance up to and including each hour."""
    crossed = np.logical_or.accumulate(paths > threshold, axis=1)
    return crossed.mean(axis=0)


def make_figure(output):
    """Compare real paths with an artificial coupling of the same hourly draws."""
    paths = np.load(ROOT / "results/chronos/samples.npy", allow_pickle=False)
    if paths.shape != (128, 12) or not np.isfinite(paths).all():
        raise ValueError("Expected 128 finite trajectories, each 12 hours long.")
    rank_matched = np.sort(paths, axis=0)
    levels = [0.1, 0.5, 0.9]
    quantiles = np.quantile(paths, levels, axis=0)
    np.testing.assert_array_equal(quantiles, np.quantile(rank_matched, levels, axis=0))
    lower, median, upper = quantiles
    threshold = 10.0
    hours = np.arange(1, paths.shape[1] + 1)
    original = first_crossing_probability(paths, threshold)
    artificial = first_crossing_probability(rank_matched, threshold)

    # Position panels in physical points to keep type readable in the book.
    width, height = 396, 126
    style = dict(RC, **{"axes.spines.left": False})
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width / 72, height / 72))
        band = fig.add_axes([40 / width, 27 / height, 145 / width, 86 / height])
        risk = fig.add_axes([236 / width, 27 / height, 126 / width, 86 / height])
        band.set_ylabel("Oil temperature")
        risk.set_ylabel("Paths above 10 °C so far")
        for panel in (band, risk):
            panel.set(xlim=(0.9, 12.1), xticks=[1, 3, 6, 9, 12], xlabel="Forecast lead (hours)")
            panel.tick_params(axis="both", length=0, pad=3)
            panel.set_axisbelow(True)
            panel.grid(axis="y", color=GRID, lw=0.5)
        band.fill_between(hours, lower, upper, color=BLUE_LIGHT, label="10th–90th percentiles")
        band.plot(hours, median, color=TEAL, lw=1.5, label="Median")
        band.axhline(threshold, color=GREY, ls=(0, (4, 2.3)), lw=0.85)
        band.set(ylim=(7.0, 12.8), yticks=[8, 10, 12], yticklabels=["8 °C", "10 °C", "12 °C"])
        band.legend(loc="upper left", borderaxespad=0, frameon=False, fontsize=7.5,
                    handlelength=1.8, handletextpad=0.5, labelspacing=0.35)

        risk.set(ylim=(0, .90), yticks=[0, .2, .4, .6])
        risk.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        risk.axhline(.60, color=GREY, lw=.85, ls=(0, (1.25, 2)))
        for values, name, color, line_style, marker, shift in [
            (original, "Original paths", TEAL, "-", "o", 2),
            (artificial, "Rank-matched paths", RUST, "--", "s", -2),
        ]:
            risk.plot(hours, values, color=color, lw=1.35, ls=line_style,
                      marker=marker, ms=2.7, markeredgewidth=0, label=name, clip_on=False)
            risk.annotate(f"{values[-1]:.1%}", xy=(hours[-1], values[-1]),
                          xytext=(4, shift), textcoords="offset points",
                          color=color, weight="bold", fontsize=7.5, va="center")
        risk.legend(loc="upper left", borderaxespad=0, frameon=False, fontsize=7.5,
                    handlelength=2.0, handletextpad=0.5, labelspacing=0.35)
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "path_dependence.pdf")
        fig.savefig(output / "path_dependence.png", dpi=320)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/paths")
    make_figure(parser.parse_args().out)
