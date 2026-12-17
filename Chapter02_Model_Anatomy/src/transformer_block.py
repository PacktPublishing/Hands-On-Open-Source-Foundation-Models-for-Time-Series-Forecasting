"""Figure 2.4: one transformer block, drawn with the shapes of the chapter's causal-attention code.

Six patches of width 16 enter as a 6 x 16 grid, pass through normalisation, causal attention (a 6 x 6 lower-triangular
weight grid), a residual add, normalisation, a feed-forward network that widens each row to 64 numbers and narrows it
back, and a second residual add. The grid that leaves has the same shape as the grid that entered.
No data or model is needed. Run from the chapter folder: python src/transformer_block.py --out runs/block
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from book_style import SERIES, INK, INK_2, GRID, BLUE_LIGHT, ORANGE_LIGHT

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = SERIES[0], SERIES[1]
CARD = "#f3f6fa"
W, H = 396, 112


def main(out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    rng = np.random.default_rng(3)

    def text(x, y, s, size=6.8, color=INK, weight="normal", ha="center", va="center", style="normal"):
        ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, fontstyle=style, zorder=6)

    def rbox(x, y, w, h, face=CARD, edge=GRID, lw=0.6, r=5, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))

    def arrow(p, q, color=INK_2, lw=0.8, conn="arc3"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, connectionstyle=conn, zorder=4))

    def badge(x, y, n):
        ax.add_patch(Circle((x, y), 5.4, facecolor=INK, edgecolor="none", zorder=5))
        text(x, y + 0.2, str(n), size=6.4, color="white", weight="bold")

    def grid(x, y, rows, cols, c, shade=None, edge="white"):
        for i in range(rows):
            for j in range(cols):
                face = shade(i, j) if shade else BLUE
                ax.add_patch(Rectangle((x + j * c, y + i * c), c, c, facecolor=face, edgecolor=edge,
                                       linewidth=0.35, zorder=3))

    def plus(x, y):
        ax.add_patch(Circle((x, y), 5.0, facecolor="white", edgecolor=INK_2, linewidth=0.7, zorder=5))
        text(x, y + 0.1, "+", size=8, color=INK)

    tones = ["#2a78d6", "#5b97e0", "#8db7ea", "#cde2fb"]
    mid = 53                                  # y of the main flow

    # ---- input: six tokens of width 16 --------------------------------------------------------------------------
    c = 2.1
    x0 = 4
    grid(x0, mid - 3 * c, 6, 16, c, shade=lambda i, j: tones[(i * 7 + j * 3) % 4])
    text(x0 + 8 * c, mid - 3 * c - 7, "6 tokens", size=6.4, color=INK_2)
    text(x0 + 8 * c, mid + 3 * c + 6.5, "(6, 16)", size=6.4, color=INK_2)
    xa = x0 + 16 * c

    # ---- card helper ---------------------------------------------------------------------------------------------
    top, ch = 22, 66

    def card(x, w, n, title, lines):
        rbox(x, top, w, ch)
        badge(x + 8, top + 9, n)
        text(x + 16, top + 9.3, title, size=7, weight="bold", ha="left")
        for k, s in enumerate(lines):
            text(x + w / 2, top + ch - 13 + 7.0 * k, s, size=5.9, color=INK_2)

    # 1 Norm
    x1, w1 = xa + 9, 50
    card(x1, w1, 1, "Norm", ["rescale", "each row"])
    for i in range(6):                      # rows with very different sizes become comparable
        ax.add_patch(Rectangle((x1 + 7, mid - 11 + 4.0 * i), 9 * (0.5 + (i % 3) * 0.6), 2.8, facecolor=BLUE_LIGHT,
                               edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((x1 + 33, mid - 11 + 4.0 * i), 11, 2.8, facecolor=BLUE, edgecolor="none", zorder=3))
    arrow((x1 + 24, mid + 0.4), (x1 + 31, mid + 0.4), lw=0.6)
    arrow((xa + 1.5, mid), (x1, mid))

    # 2 Attention
    x2, w2 = x1 + w1 + 8, 78
    card(x2, w2, 2, "Attention", ["each row: weights", "over earlier tokens"])
    c2 = 3.9
    gx, gy = x2 + w2 / 2 - 3 * c2, mid - 3 * c2 - 1
    wts = rng.dirichlet(np.ones(6), size=6)

    def att(i, j):
        if j > i:
            return "white"
        v = 0.25 + 0.75 * (j == i) * 0.6 + 0.4 * wts[i, j]
        return tones[0] if v > 0.75 else tones[1] if v > 0.55 else tones[2]
    grid(gx, gy, 6, 6, c2, shade=att, edge=GRID)
    text(gx + 6 * c2 + 3, gy + 1.5 * c2, "$-\\infty$", size=5.6, color=INK_2, ha="left")
    text(gx - 3, gy + 6 * c2 - 2, "6×6", size=5.6, color=INK_2, ha="right")
    arrow((x1 + w1, mid), (x2, mid))

    # + residual 1
    p1 = x2 + w2 + 9
    plus(p1, mid)
    arrow((x2 + w2, mid), (p1 - 5, mid))

    # 3 Norm
    x3, w3 = p1 + 9, 44
    card(x3, w3, 3, "Norm", ["rescale", "each row"])
    for i in range(6):
        ax.add_patch(Rectangle((x3 + 16, mid - 11 + 4.0 * i), 12, 2.8, facecolor=BLUE, edgecolor="none", zorder=3))
    arrow((p1 + 5, mid), (x3, mid))

    # 4 Feed-forward
    x4, w4 = x3 + w3 + 8, 82
    card(x4, w4, 4, "Feed-forward", ["each row alone:", "16 → 64 → 16"])
    bw = 3.2
    cx = x4 + w4 / 2
    for k, (n, col) in enumerate(((16, BLUE), (64, ORANGE), (16, BLUE))):
        hgt = 0.46 * n
        xx = cx - 22 + 22 * k
        for r in range(n):
            ax.add_patch(Rectangle((xx - bw / 2, mid - hgt / 2 + 0.5 + r * 0.46), bw, 0.46,
                                   facecolor=col if r % 2 == 0 else (BLUE_LIGHT if col == BLUE else ORANGE_LIGHT),
                                   edgecolor="none", zorder=3))
    text(cx + 6, mid - 10, "φ", size=7, color=ORANGE, ha="left")
    arrow((cx - 18, mid + 0.5), (cx - 4, mid + 0.5), lw=0.6)
    arrow((cx + 4, mid + 0.5), (cx + 18, mid + 0.5), lw=0.6)
    arrow((x3 + w3, mid), (x4, mid))

    # + residual 2
    p2 = x4 + w4 + 9
    plus(p2, mid)
    arrow((x4 + w4, mid), (p2 - 5, mid))

    # ---- output grid -------------------------------------------------------------------------------------------
    xo = p2 + 9
    grid(xo, mid - 3 * c, 6, 16, c, shade=lambda i, j: tones[(i * 5 + j * 2 + 1) % 4])
    text(xo + 8 * c, mid - 3 * c - 7, "same shape", size=6.4, color=INK_2)
    text(xo + 8 * c, mid + 3 * c + 6.5, "(6, 16)", size=6.4, color=INK_2)
    arrow((p2 + 5, mid), (xo, mid))

    # ---- residual connections (shortcuts) ---------------------------------------------------------------------
    ry = 11
    for a, b in ((xa + 4.5, p1), (p1 + 7, p2)):
        ax.plot([a, a, b], [mid, ry, ry], color=INK_2, lw=0.7, zorder=2)
        arrow((b, ry), (b, mid - 5), lw=0.7)
    text((xa + 4.5 + p1) / 2, ry - 5.5, "residual connection: add the input back", size=5.9, color=INK_2,
         style="italic")
    text((p1 + 7 + p2) / 2, ry - 5.5, "residual connection", size=5.9, color=INK_2, style="italic")

    # ---- bracket: repeated L times -----------------------------------------------------------------------------
    by = top + ch + 6
    ax.plot([x1, x1, p2 + 5, p2 + 5], [by - 3, by, by, by - 3], color=INK_2, lw=0.6, zorder=2)
    text((x1 + p2) / 2, by + 6.5, "one transformer block; the backbone stacks L of them", size=6.4, color=INK_2)

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "transformer_block.pdf")
    fig.savefig(out / "transformer_block.png", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/block")
    main(parser.parse_args().out)
