# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Draw the four figures of the chapter that are plots, as printed in the book, from the stored results.

Run from the chapter folder in the env-ft-core environment (about ten seconds; nothing trains, and Chapter 3's
folder must sit beside this one):

    python scripts/make_chapter_figures.py

It writes a PDF (the book's file) and a PNG of each figure to results/figures/:

    fig_ch04_protocol_timeline          Figure 4.1: the leakage-safe protocol on one time axis
    fig_ch04_first_finetune_curves      Figure 4.2: validation loss of the first full fine-tune of Chronos-Bolt
    fig_ch04_forgetting                 Figure 4.4: forgetting and transfer of Chronos-Bolt, F_X(Y) in percent
    fig_ch04_mcb_after_finetuning       Figure 4.5: MCB after fine-tuning on D1 and D3

Every number comes from results/tables/ and results/figures/*_source.csv, which the notebooks wrote (Notebooks 00,
01, 10 and 12), so the figures show the same results as the notebooks, drawn in the book's style. Figures 4.3 and
4.6 are diagrams drawn in the book's LaTeX source, not plots.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ch04_finetune.bridge import connect  # noqa: E402

CH4 = ROOT
TAB = ROOT / "results" / "tables"
SRC = ROOT / "results" / "figures"
OUT = ROOT / "results" / "figures"

# the book's style: DejaVu Sans 7.5 pt, no titles inside the figures, a light grid, five colours in fixed order
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID, LIGHT = "#0b0b0b", "#52514e", "#e4e3df", "#c9c7c1"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def save(fig, name):
    """PDF without time stamps (so a re-run writes the same file) and a PNG for quick viewing."""
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", f"results/figures/{name}.pdf and .png")


def sgn(v, fmt="+.1f"):
    """Signed number with a true minus sign, as in the text."""
    return format(v, fmt).replace("-", "\u2212")


# ---------------------------------------------------------------------------------------------------
# Figure 4.1: the leakage-safe protocol on one time axis (whole history, then a zoom on the recent years)
# ---------------------------------------------------------------------------------------------------
def protocol_timeline():
    src = pd.read_csv(SRC / "fig_ch04_00_protocol_timeline_source.csv", parse_dates=["start", "end"])
    first = {"D1": "1999-05-16", "D3": "1982-01-01", "B1": "1986-01-02", "B2": "1986-10-08"}
    rows = [("D1", "D1, D2 (daily)"), ("D3", "D3, D4 (monthly)"), ("B1", "B1 oil (daily)"),
            ("B2", "B2 yields (daily)")]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(5.6, 1.6), gridspec_kw={"width_ratios": [1.55, 1]})
    for ax in (a0, a1):
        for i, (ds, _) in enumerate(rows):
            d = src[src.dataset == ds]
            tr = d[d.block == "training"].iloc[0]
            va = d[d.block == "validation"].iloc[0]
            te = d[d.block == "test"]
            y = len(rows) - 1 - i
            blocks = [(pd.Timestamp(first[ds]), tr.start, LIGHT), (tr.start, tr.end, SLOT[0]),
                      (va.start, va.end, SLOT[3]), (te.start.min(), te.end.max(), SLOT[1])]
            for a, b, c in blocks:
                if b > a:
                    ax.barh(y, mdates.date2num(b) - mdates.date2num(a), left=mdates.date2num(a), height=0.56,
                            color=c, edgecolor="white", linewidth=0.6)
            ax.plot([mdates.date2num(te.start.min())] * 2, [y - 0.42, y + 0.42], color=INK, lw=0.8, ls=(0, (2, 1.5)))
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[1] for r in rows][::-1])
        ax.grid(axis="y", visible=False)
        ax.xaxis_date()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    a0.set_xlim(mdates.date2num(pd.Timestamp("1981-06-01")), mdates.date2num(pd.Timestamp("2027-03-01")))
    a0.xaxis.set_major_locator(mdates.YearLocator(10))
    a0.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a1.set_xlim(mdates.date2num(pd.Timestamp("2020-01-01")), mdates.date2num(pd.Timestamp("2026-12-31")))
    a1.xaxis.set_major_locator(mdates.YearLocator(2))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a1.set_yticklabels([])
    a1.text(0.99, -0.34, "zoom: 2020 to 2026", transform=a1.transAxes, ha="right", va="top", color=MUTED,
            fontsize=6.8)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(color=LIGHT, label="older history, never trained on"), Patch(color=SLOT[0], label="training rows"),
         Patch(color=SLOT[3], label="validation windows"), Patch(color=SLOT[1], label="Chapter 3 test windows"),
         Line2D([], [], color=INK, lw=0.8, ls=(0, (2, 1.5)), label="cut")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=False,
               handlelength=1.2, columnspacing=1.0, fontsize=6.8)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_ch04_protocol_timeline")


# ---------------------------------------------------------------------------------------------------
# Figure 4.2: validation loss of the first fine-tune on D1 and D3, with the test outcome
# ---------------------------------------------------------------------------------------------------
def first_curves():
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 1.8))
    t01 = {"D1": pd.read_csv(TAB / "table_ch04_01_D1_by_horizon.csv").set_index("horizon"),
           "D3": pd.read_csv(TAB / "table_ch04_01_D3_by_horizon.csv").set_index("horizon")}
    names = {"D1": "D1, daily temperature", "D3": "D3, monthly metal prices"}
    for ax, ds in zip(axes, ["D1", "D3"]):
        c = pd.read_csv(SRC / f"fig_ch04_01_curve_{ds}_source.csv")
        z = c.val_loss.iloc[0]
        k = c.val_loss.idxmin()
        ax.axhline(z, color=MUTED, lw=0.9, ls=(0, (3, 2)))
        ax.plot(c.step, c.val_loss, color=SLOT[0], lw=1.4, marker="o", ms=3.2, mec="white", mew=0.5, zorder=3)
        ax.scatter([c.step[k]], [c.val_loss[k]], marker="*", s=95, color=SLOT[1], edgecolor="white", lw=0.5,
                   zorder=4)
        ax.axvspan(c.step[k], c.step.iloc[-1], color=GRID, alpha=0.55, lw=0)
        gain = 100 * (c.val_loss[k] / z - 1)
        ax.annotate(f"kept: step {int(c.step[k])}, validation loss {sgn(gain)}%", (c.step[k], c.val_loss[k]),
                    xytext=(0, -9), textcoords="offset points", ha="center", va="top", fontsize=6.8)
        ax.text(c.step.iloc[0] + 3, z, "zero-shot", va="bottom", ha="left", fontsize=6.8, color=MUTED)
        m = t01[ds].loc["mean"]
        zs = m.iloc[0]
        ft = m.iloc[1]
        gl = pd.read_csv(TAB / "table_ch04_10_global.csv").set_index(["dataset", "model"])
        chg = gl.loc[(ds, "Chronos-Bolt (small) · full fine-tune"), "MASE vs Chronos-Bolt (small) · zero-shot %"]
        ax.text(0.98, 0.97, f"test MASE {zs:.3f} → {ft:.3f} ({sgn(chg)}%)",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=LIGHT, lw=0.6))
        ax.set_xlabel("training step")
        ax.set_ylabel("validation loss")
        ax.text(0.0, 1.03, names[ds], transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
                fontweight="bold")
        ax.set_xlim(-8, c.step.iloc[-1] + 8)
    axes[0].set_ylim(9.25, 10.8)
    axes[1].set_ylim(3.15, 4.7)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_ch04_first_finetune_curves")


# ---------------------------------------------------------------------------------------------------
# Figure 4.4: forgetting and transfer, F_X(Y) in percent
# ---------------------------------------------------------------------------------------------------
def forgetting():
    f = pd.read_csv(TAB / "table_ch04_10_forgetting.csv")
    f = f[f.run != "WiSE-FT"]  # WiSE-FT chose alpha = 1 on both datasets, so its rows repeat the full fine-tune
    names = {"full fine-tune": "full", "LoRA": "LoRA", "full fine-tune + L2-SP": "full + L2-SP",
             "full fine-tune + replay": "full + replay"}
    labels = [f"{r['trained on']} · {names[r.run]}" for _, r in f.iterrows()]
    cols = ["D1", "D3", "B1", "B2"]
    v = f[cols].to_numpy(float)
    lim = np.abs(v).max()
    cmap = LinearSegmentedColormap.from_list("div", [SLOT[0], "#f2f1ee", SLOT[1]])
    fig, ax = plt.subplots(figsize=(3.9, 2.35))
    ax.imshow(v, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, sgn(v[i, j]), ha="center", va="center", fontsize=7, color=INK)
            if f.iloc[i]["trained on"] == cols[j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
    ax.set_xticks(range(4))
    ax.set_xticklabels(["D1\ntemperature", "D3\nmetals", "B1\noil", "B2\nyields"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(3.5, color="white", lw=2.5)
    ax.set_ylabel("fine-tuned on · strategy")
    ax.set_xlabel("test MASE change on each dataset, % (framed: the training dataset)", labelpad=4)
    fig.tight_layout()
    save(fig, "fig_ch04_forgetting")


# ---------------------------------------------------------------------------------------------------
# Figure 4.5: MCB after fine-tuning, every Chapter 3 model and the eight deployed runs, D1 and D3
# ---------------------------------------------------------------------------------------------------
STRAT_SHORT = {"zero-shot, context chosen on validation": "context", "head only": "head",
               "full fine-tune": "full"}


def mcb_after(ch3: Path):
    """Notebook 12's MCB test, recomputed from the stored per-forecast scores with the chapter's own functions."""
    from ch03_zeroshot.robustness import mcb
    from ch04_finetune.report import AutoNames, ch3_scores, load_runs
    from ch04_finetune.study import deployed
    names = AutoNames()
    scores = pd.read_csv(TAB / "scores_per_forecast.csv")
    runs = load_runs(CH4, ["D1", "D3"])
    models = ["chronos-bolt", "chronos2", "timesfm25", "ttm", "moment", "moirai11", "toto1", "lag-llama"]

    def label(m):
        n = names[m]
        if " · " in n:
            base, strat = n.split(" · ", 1)
            n = f"{base} · {STRAT_SHORT.get(strat, strat)}"
        return n

    W, H = 5.6, 3.3
    fig = plt.figure(figsize=(W, H))
    lab_w, plot_w, bottom, top = 1.42, 1.2, 0.33, 0.24          # inches
    axes = [fig.add_axes([(x0 + lab_w) / W, bottom / H, plot_w / W, (H - bottom - top) / H]) for x0 in (0.0, 2.8)]
    results = {}
    for ax, x0, ds, title in zip(axes, (0.0, 2.8), ["D1", "D3"], ["D1, daily temperature", "D3, monthly metal prices"]):
        dep = [deployed(runs, ds, k) for k in models]
        s = pd.concat([ch3_scores(ch3, None, [ds]), scores[(scores.dataset == ds) & scores.model.isin(dep)]],
                      ignore_index=True)
        res = mcb(s)
        results[ds] = res
        y = list(range(len(res)))[::-1]
        best = res.iloc[0]
        ax.axvspan(best["lower"], best["upper"], color=GRID, zorder=0, lw=0)
        for yi, (k, r) in zip(y, res.iterrows()):
            col = SLOT[1] if r["worse_than_best"] else SLOT[0]
            ax.plot([r["lower"], r["upper"]], [yi, yi], color=col, lw=1.0, solid_capstyle="round", zorder=2)
            ax.plot(r["mean_rank"], yi, "o", color=col, ms=2.6, mec="white", mew=0.4, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{label(k)}  {r['mean_rank']:.1f}" for k, r in res.iterrows()], fontsize=5.0)
        for tl, k in zip(ax.get_yticklabels(), res.index):
            if "__" in k:
                tl.set_fontweight("bold")
                tl.set_color(INK)
        ax.tick_params(axis="y", length=0, pad=1.5)
        ax.tick_params(axis="x", labelsize=6.3)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.8, len(res) - 0.2)
        ax.set_xlabel("mean rank on MASE (lower is better)", fontsize=6.5)
        fig.text((x0 + 0.05) / W, (H - top + 0.06) / H, title, fontsize=6.6, fontweight="bold", ha="left",
                 va="bottom")
        fig.text((x0 + 0.05 + (1.4 if ds == "D1" else 1.72)) / W, (H - top + 0.06) / H,
                 f"{res.attrs['n_models']} models, {res.attrs['n_tasks']} tasks, CD {res.attrs['cd']:.1f}",
                 fontsize=6.2, ha="left", va="bottom", color=MUTED)
    lo = min(r["lower"].min() for r in results.values()) - 1
    hi = max(r["upper"].max() for r in results.values()) + 1
    for ax in axes:
        ax.set_xlim(lo, hi)
        ax.set_xticks([10, 20, 30, 40])
    save(fig, "fig_ch04_mcb_after_finetuning")
    for ds, res in results.items():
        ok = res.index[~res["worse_than_best"]]
        print(f"{ds}: {res.attrs['n_models']} models, {res.attrs['n_tasks']} tasks, CD {res.attrs['cd']:.2f}, "
              f"best {names[res.index[0]]} {res.iloc[0]['mean_rank']:.2f}, {len(ok)} not worse")


def main() -> None:
    roots = connect(ROOT)  # finds Chapter 3, checks its data and puts its code on the path
    protocol_timeline()
    first_curves()
    forgetting()
    mcb_after(roots.ch3)


if __name__ == "__main__":
    main()
