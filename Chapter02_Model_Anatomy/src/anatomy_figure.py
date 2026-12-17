"""Figure 2.1: the six stages of one Chronos-T5-Small forecast on ETTh1.

A step-by-step flow diagram: numbered stage cards that show the real data at each stage (readings, scaled values,
token IDs, the embedding lookup, the attention pattern, the model's probabilities for midnight and three of the 128
sample paths), with a short note under each card on what other models do at the same stage.

Data: results/chronos/token_trace.csv, manifest.json, samples.npy and midnight_probs.csv (the model's probabilities
for the first forecast hour, written by src/midnight_probs.py). No model is loaded.
Run from the chapter folder: python src/anatomy_figure.py --out runs/anatomy
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from book_style import SERIES, INK, INK_2, GRID, BLUE_LIGHT, ORANGE_LIGHT

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN = SERIES[0], SERIES[1], SERIES[2]
CARD = "#f3f6fa"        # pale fill of a stage card
BAND = "#fbf3ec"        # pale fill of the pre-training band
MONO = "DejaVu Sans Mono"

W, H = 396, 266          # print points: 5.5 in wide


def main(out):
    trace = list(csv.DictReader((ROOT / "results/chronos/token_trace.csv").open(encoding="utf-8")))
    ot = np.array([float(r["ot_c"]) for r in trace])
    scaled = np.array([float(r["scaled"]) for r in trace])
    ids = [int(r["token_id"]) for r in trace]
    scale = json.loads((ROOT / "results/chronos/manifest.json").read_text())["mean_absolute_scale"]
    samples = np.load(ROOT / "results/chronos/samples.npy")
    rows = list(csv.DictReader((ROOT / "results/chronos/midnight_probs.csv").open(encoding="utf-8")))
    probs = np.array([[float(r["token_id"]) for r in rows], [float(r["probability"]) for r in rows]])
    lo, hi = np.quantile(samples[:, 0], [0.1, 0.9])

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")

    def text(x, y, s, size=7.5, color=INK, weight="normal", ha="left", va="center", family=None, style="normal"):
        ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                family=family or "DejaVu Sans", fontstyle=style, zorder=6)

    def rbox(x, y, w, h, face, edge=GRID, lw=0.6, r=5, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))

    def cell(x, y, w, h, s, face="white", edge=INK_2, color=INK, size=6.6, weight="normal"):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=0.5, zorder=3))
        text(x + w / 2, y + h / 2 + 0.3, s, size=size, color=color, ha="center", family=MONO, weight=weight)

    def arrow(p, q, color=INK_2, lw=0.8, style="-|>", conn="arc3"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, connectionstyle=conn, zorder=4))

    def badge(x, y, n):
        ax.add_patch(Circle((x, y), 6.2, facecolor=INK, edgecolor="none", zorder=5))
        text(x, y + 0.2, str(n), size=7, color="white", weight="bold", ha="center")

    # ---- pre-training band: where the weights come from -------------------------------------------------------
    rbox(0.5, 0.5, W - 1, 40, BAND, edge="none", r=6)
    text(10, 11, "Pre-training (done once, before any forecast)", size=7.5, weight="bold", color=ORANGE)
    xs = np.linspace(0, 1, 30)
    for k, off in enumerate((20, 26, 32)):
        ax.plot(12 + 40 * xs, off + 2.2 * np.sin(6 * xs + k * 1.7) + 0.6 * k, color=BLUE, lw=0.7, zorder=3)
    text(58, 26, "many series", size=7, color=INK_2)
    arrow((104, 26), (120, 26))
    for i in range(8):
        hidden = i >= 6
        ax.add_patch(Rectangle((126 + 8.5 * i, 21), 7.5, 10, facecolor="white" if hidden else BLUE_LIGHT,
                               edgecolor=ORANGE if hidden else BLUE, lw=0.6, hatch="////" if hidden else None,
                               zorder=3))
    text(198, 26, "hide the next values\nand predict them", size=7, color=INK_2)
    arrow((268, 26), (284, 26))
    for k in range(3):
        rbox(290 + 2.5 * k, 18 + 2.5 * k, 22, 12, "white", edge=BLUE, lw=0.6, r=1.5, z=3 + k)
    text(306, 30.5, "θ*", size=7.5, color=BLUE, ha="center", style="italic")
    text(322, 26, "update the\nshared weights", size=7, color=INK_2)

    # ---- the six stage cards ------------------------------------------------------------------------------------
    cw, ch, gap = 124, 100, 12
    top1, top2 = 50, 50 + ch + 16
    cols = [0.5, 0.5 + cw + gap, 0.5 + 2 * (cw + gap)]
    names = ["Scale", "Tokenise", "Embed", "Mix", "Output head", "Unscale and decode"]
    other = [
        "Others: mean and s.d. (most),\nmedian and IQR (Lag-Llama)",
        "Others: a patch of 16 to 96\nvalues, or 84 lags per hour",
        "Others: a linear map or small\nMLP of the whole patch",
        "Others: decoder only, recurrent\n(TiRex), MLP mixer (TTM)",
        "Others: quantiles, a Student-t\nor a mixture of distributions",
        "Others: direct heads write a\nblock of steps, no sampling",
    ]
    cards = []
    for k in range(6):
        x, y = cols[k % 3], (top1 if k < 3 else top2)
        cards.append((x, y))
        rbox(x, y, cw, ch, CARD, edge="#d6dde6", lw=0.6, r=6)
        badge(x + 11, y + 11, k + 1)
        text(x + 21, y + 11.3, names[k], size=7.5, weight="bold")
        ax.plot([x + 6, x + cw - 6], [y + ch - 25, y + ch - 25], color="#d6dde6", lw=0.5, zorder=2)
        text(x + 7, y + ch - 13, other[k], size=6.3, color=INK_2, va="center")
    # arrows between cards, and the wrap from card 3 to card 4
    for k in (0, 1, 3, 4):
        x, y = cards[k]
        arrow((x + cw + 1.5, y + 40), (x + cw + gap - 1.5, y + 40))
    x3, y3 = cards[2]
    x4, y4 = cards[3]
    mid = y3 + ch + 8
    ax.plot([x3 + cw / 2, x3 + cw / 2, x4 + cw / 2], [y3 + ch + 1, mid, mid], color=INK_2, lw=0.8, zorder=4)
    arrow((x4 + cw / 2, mid), (x4 + cw / 2, y4 - 1))
    text(W / 2 + 2, mid - 3.2, "weights θ* stay fixed: the model forecasts our series zero-shot",
         size=6.3, color=INK_2, ha="center", style="italic")

    # 1 Scale: readings divided by the mean absolute value of the context
    x, y = cards[0]
    text(x + 7, y + 28, "°C", size=6.3, color=INK_2)
    text(x + 7, y + 45, f"÷ {scale:.2f}", size=6.3, color=INK_2)
    for i in range(3):
        cell(x + 42 + 26 * i, y + 22, 25, 12, f"{ot[-3 + i]:.2f}" if i < 2 else f"{ot[-1]:.3f}",
             face="white" if i < 2 else BLUE_LIGHT)
        cell(x + 42 + 26 * i, y + 39, 25, 12, f"{scaled[-3 + i]:.3f}", face="white" if i < 2 else BLUE_LIGHT)
    text(x + 7, y + 66, "divide each reading by the mean\nabsolute value of the context", size=6.3, color=INK)

    # 2 Tokenise: a ruler of 4,093 bins; each scaled value takes the ID of its bin
    x, y = cards[1]
    ax.plot([x + 8, x + cw - 8], [y + 26, y + 26], color=INK_2, lw=0.6, zorder=3)
    for t in np.linspace(x + 8, x + cw - 8, 25):
        ax.plot([t, t], [y + 23.5, y + 28.5], color=INK_2, lw=0.35, zorder=3)
    text(x + 8, y + 33, "−15", size=6, color=INK_2, ha="center")
    text(x + cw - 8, y + 33, "15", size=6, color=INK_2, ha="center")
    pos = x + 8 + (cw - 16) * (scaled[-1] + 15) / 30
    ax.plot([pos], [y + 26], marker="v", color=BLUE, ms=3.5, zorder=4)
    labels = [str(ids[-3]), str(ids[-2]), str(ids[-1]), "EOS"]
    for i, s in enumerate(labels):
        cell(x + 8 + 27 * i, y + 40, 26, 12, s, face=BLUE_LIGHT if i == 2 else "white",
             weight="bold" if i == 2 else "normal")
    text(x + 7, y + 66, "4,093 bins between −15 and 15;\na value takes the ID of its bin", size=6.3)

    # 3 Embed: row 2170 of a 4,096 x 512 table becomes the token's vector
    x, y = cards[2]
    for r in range(5):
        for c in range(6):
            hit = r == 3
            ax.add_patch(Rectangle((x + 8 + 6.5 * c, y + 20 + 6 * r), 6, 5.5,
                                   facecolor=BLUE if hit else "#e8e8e4", edgecolor="none", zorder=3))
    arrow((x + 50, y + 38), (x + 64, y + 38))
    shades = [BLUE, "#7fb0ea", "#174e8f", BLUE_LIGHT, BLUE, "#5d96dd"]
    for c, s in enumerate(shades):
        ax.add_patch(Rectangle((x + 68 + 8 * c, y + 33), 7.5, 10, facecolor=s, edgecolor="white", lw=0.4,
                               zorder=3))
    text(x + 92, y + 50, "512 numbers", size=6, color=INK_2, ha="center")
    text(x + 7, y + 66, f"look up row {ids[-1]} of a learned\n4,096 × 512 table", size=6.3)

    # 4 Mix: six encoder blocks read every hour, six decoder blocks read the encoder and earlier draws
    x, y = cards[3]
    n = 5
    for r in range(n):
        for c in range(n):
            ax.add_patch(Rectangle((x + 10 + 6 * c, y + 19 + 5.4 * r), 5.5, 5, facecolor=BLUE, edgecolor="none",
                                   zorder=3))
            ax.add_patch(Rectangle((x + 70 + 6 * c, y + 19 + 5.4 * r), 5.5, 5,
                                   facecolor=BLUE if c <= r else "white", edgecolor=GRID, lw=0.3, zorder=3))
    text(x + 25, y + 51, "encoder ×6", size=6, color=INK_2, ha="center")
    text(x + 85, y + 51, "decoder ×6", size=6, color=INK_2, ha="center")
    arrow((x + 44, y + 32), (x + 66, y + 32))
    text(x + 7, y + 66, "every hour reads every hour;\nthe forecast reads earlier draws", size=6.3)

    # 5 Output head: the model's probabilities for midnight over the bins around the last token
    x, y = cards[4]
    sel = (probs[0] >= 2158) & (probs[0] <= 2182)
    pid, pp = probs[0][sel], probs[1][sel]
    bw = (cw - 20) / len(pid)
    base = y + 48
    for i, (t, p) in enumerate(zip(pid, pp)):
        hgt = p / pp.max() * 24
        ax.add_patch(Rectangle((x + 10 + bw * i, base - hgt), bw * 0.82, hgt,
                               facecolor=ORANGE if int(t) == ids[-1] else "#f4b393", edgecolor="none", zorder=3))
    ax.plot([x + 9, x + cw - 9], [base, base], color=INK_2, lw=0.5, zorder=3)
    text(x + 10, base + 4.5, f"ID {int(pid[0])}", size=5.8, color=INK_2)
    text(x + cw - 10, base + 4.5, f"{int(pid[-1])}", size=5.8, color=INK_2, ha="right")
    k = int(np.argmax(pp))
    text(x + 10 + bw * k + bw * 0.4, base - 28, f"{ids[-1]}: {pp[k]:.1%}", size=6, color=ORANGE, ha="center")
    text(x + 7, y + 66, "a softmax gives a probability to\neach of 4,096 IDs for midnight", size=6.3)

    # 6 Unscale and decode: draw IDs, multiply bin centres by the scale, repeat for 12 hours and 128 paths
    x, y = cards[5]
    px0, px1, py0, py1 = x + 10, x + cw - 10, y + 21, y + 53
    hist = ot[-12:]
    band_lo, band_hi = np.quantile(samples, [0.1, 0.9], axis=0)
    allv = np.concatenate([hist, band_lo, band_hi])
    vmin, vmax = allv.min() - 0.2, allv.max() + 0.2

    def X(i):
        return px0 + (px1 - px0) * (i + 12) / 23

    def Y(v):
        return py1 - (py1 - py0) * (v - vmin) / (vmax - vmin)

    ax.fill_between([X(i) for i in range(12)], [Y(v) for v in band_lo], [Y(v) for v in band_hi],
                    color=ORANGE_LIGHT, lw=0, zorder=2)
    ax.plot([X(i) for i in range(-12, 0)], [Y(v) for v in hist], color=BLUE, lw=0.9, zorder=3)
    for j, c in zip((3, 17, 60), (ORANGE, "#c4501c", "#f08a57")):
        path = np.concatenate([[hist[-1]], samples[j]])
        ax.plot([X(i) for i in range(-1, 12)], [Y(v) for v in path], color=c, lw=0.6, zorder=3)
    ax.plot([X(-0.5)] * 2, [py0 - 2, py1 + 1], color=INK_2, lw=0.5, ls=(0, (2, 1.5)), zorder=3)
    text(X(-0.5) + 2, py0 - 2, "T", size=6, color=INK_2, style="italic")
    text(x + 7, y + 66, f"bin centre × {scale:.2f} °C; 128 paths;\n"
         f"midnight 80%: {lo:.2f} to {hi:.2f} °C", size=6.3)

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "anatomy_overview.pdf")
    fig.savefig(out / "anatomy_overview.png", dpi=300)
    print("saved", out / "anatomy_overview.pdf", f"midnight 80%: {lo:.3f} to {hi:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/anatomy")
    main(parser.parse_args().out)
