"""Figure of Chapter 3: the MCB test on MASE, pooled (left) and with each target counted once (right).

Usage (from the chapter folder, in the dataprep environment):
    .venv-dataprep/bin/python scripts/make_mcb_figure.py [output folder]

It writes fig_ch03_mcb_all_d13.pdf and .png to results/figures/ unless you give another folder.
Nothing is recomputed: the ranks come from results/tables/scores_per_forecast.csv through the same
function Notebook 12 uses (ch03_zeroshot.robustness.mcb), on the 35 models that forecast all four datasets.
The left panel pools the 180 tasks of D1 to D4. D2 and D4 repeat the targets of D1 and D3, so the right
panel keeps only the 90 tasks of D1 and D3: each target is counted once and the test is more conservative.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]          # the chapter folder
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "src"))
from ch03_zeroshot.capabilities import ZERO_SHOT_MODELS   # noqa: E402
from ch03_zeroshot.robustness import mcb                  # noqa: E402
from ch03_zeroshot.tables import display_names            # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
INK = "#0b0b0b"
SLOT = ["#2a78d6", "#eb6834"]          # not significantly worse than the best: blue; worse: orange
NAMES = display_names()
FMS = {r[0] for r in ZERO_SHOT_MODELS}

scores = pd.read_csv(REPO / "results" / "tables" / "scores_per_forecast.csv")
sc = scores[scores["dataset"].isin(["D1", "D2", "D3", "D4"])]
everywhere = sc.groupby("model")["dataset"].nunique()
sc = sc[sc["model"].isin(everywhere[everywhere == 4].index)]     # drops ARDL, ARIMAX, VAR and VARX
pooled = mcb(sc, "MASE")
once = mcb(sc[sc["dataset"].isin(["D1", "D3"])], "MASE")


def draw(ax, res, where):
    y = list(range(len(res)))[::-1]
    best = res.iloc[0]
    ax.axvspan(best["lower"], best["upper"], color="#e4e3df", zorder=0, lw=0)
    for yi, (k, r) in zip(y, res.iterrows()):
        colour = SLOT[1] if r["worse_than_best"] else SLOT[0]
        ax.plot([r["lower"], r["upper"]], [yi, yi], color=colour, lw=1.6, solid_capstyle="round")
        ax.plot(r["mean_rank"], yi, "o", color=colour, ms=3.6, markeredgecolor="white", markeredgewidth=0.5)
    ax.set_yticks(y, [f"{NAMES.get(k, k)}{'  (FM)' if k in FMS else ''}  {r['mean_rank']:.1f}"
                      for k, r in res.iterrows()], fontsize=6.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean rank on MASE over all tasks (lower is better)")
    ax.set_title(f"{res.attrs['n_tasks']} tasks (dataset, series, horizon, window) on {where}, "
                 f"{res.attrs['n_models']} models, CD = {res.attrs['cd']:.2f}", loc="left", fontsize=7.2, color=INK)


fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
draw(axes[0], pooled, "D1 to D4")
draw(axes[1], once, "D1 and D3")
lo = min(pooled["lower"].min(), once["lower"].min()) - 0.6
hi = max(pooled["upper"].max(), once["upper"].max()) + 0.6
for ax in axes:
    ax.set_xlim(lo, hi)                 # same rank scale in both panels
axes[0].legend(handles=[Line2D([], [], color=SLOT[0], marker="o", ms=3.6, lw=1.6, label="not significantly worse than the best"),
                        Line2D([], [], color=SLOT[1], marker="o", ms=3.6, lw=1.6, label="significantly worse than the best")],
               loc="lower left", frameon=True, framealpha=0.95, edgecolor="#e4e3df")
fig.tight_layout(w_pad=2.0)
fig.savefig(OUT / "fig_ch03_mcb_all_d13.pdf", metadata={"CreationDate": None})   # same bytes on every run
fig.savefig(OUT / "fig_ch03_mcb_all_d13.png", dpi=200)
for label, res in (("D1 to D4", pooled), ("D1 and D3", once)):
    group = [NAMES.get(m, m) for m in res.index[~res["worse_than_best"]]]
    print(f"{label}: {res.attrs['n_tasks']} tasks, CD = {res.attrs['cd']:.2f}, best {group[0]}, "
          f"{len(group)} of {res.attrs['n_models']} not significantly worse")
print("wrote", OUT / "fig_ch03_mcb_all_d13.pdf")
