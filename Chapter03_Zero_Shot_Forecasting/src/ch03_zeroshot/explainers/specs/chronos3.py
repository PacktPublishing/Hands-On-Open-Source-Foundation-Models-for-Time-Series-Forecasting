"""Chronos-3 explainers (the bonus notebooks in bonus/chronos3/); the five sizes share one design.

Checked against chronos-forecasting 3.0.0 (chronos/chronos3/model.py, layers.py, aggregation.py) and the
checkpoints' config.json files (snapshots in data/model_configs/chronos3-*.json, 7 Dec 2026).
"""
import sys
from pathlib import Path

from ..explainer import (ACCENT, GREY, INK, SIZE_H, AttentionGridC, Chip, Chips, Explainer, FanV, PatchToTokenV,
                         SeriesRowsStacked, Step, Text, draw_explainer_h)

NB = " "   # keeps short expressions on one line
MATH_ASINH = r"$\tilde{x}=\mathrm{arcsinh}\left(\dfrac{x-\mu}{\sigma}\right)$"

# size: (blocks, width, heads, feed-forward width, parameters as Amazon states them)
SIZES = {"tiny": (4, 384, 8, 1536, "25M"), "mini": (6, 512, 8, 2048, "46M"), "small": (12, 768, 12, 3072, "156M"),
         "base": (24, 1024, 16, 4096, "473M"), "large": (36, 1536, 24, 6144, "1.5B")}
WORDS = {4: "Four", 6: "Six", 12: "Twelve", 24: "24", 36: "36"}


def make(size="small"):
    n, d, h, ff, params = SIZES[size]
    return Explainer(
        title=f"How Chronos-3 ({size}) makes a forecast",
        subtitle=f"Amazon · {params} parameters · encoder-only transformer · zero-shot",
        steps=[
            Step("1. One row per series", "yellow", [
                Text("The target and its covariates form one group. A ? is a value not known yet.", space_after=0.08),
                SeriesRowsStacked([("Target", "temperature", False),
                                   ("Known ahead", "day length", True),
                                   ("Past only", "NAO index", False)],
                                  colors=["#2f2f2f", "#2e8a5f", "#9a7b33"], space_after=0.12),
                Text("Several targets, such as five metal prices, can share one group.", size=SIZE_H["small"],
                     color=GREY, space_after=0.0),
            ]),
            Step("2. Scale, then cut into patches", "green", [
                Text("Each row is scaled by its own past mean μ and standard deviation σ, then squashed by "
                     "arcsinh.", space_after=0.06),
                Chips([Chip([MATH_ASINH], math=True)], pad=0.04, space_after=0.1),
                PatchToTokenV(caption="one patch = 16 steps", token_label=f"one token: {d:,} numbers" if d < 1000 else f"token: {d:,} numbers"),
            ]),
            Step(f"3. {WORDS[n]} blocks mix the tokens", "orange", [
                Text("Each layer starts with RMSNorm and has a shortcut around it. The orange REG token marks where "
                     "the future starts.", space_after=0.04),
                AttentionGridC(["temperature", "day length", "NAO index"]),
                Chips([Chip(["**Time attention:** along the row (RoPE), its sharpness scaled by log of the row's "
                             "length"], align="left", edge=ACCENT["blue"], lw=1.3)], pad=0.05, space_after=0.05),
                Chips([Chip(["**Group attention:** down the column; each row turns by its own learned angle"],
                            align="left", edge=ACCENT["red"], lw=1.5)], pad=0.05, space_after=0.05),
                Chips([Chip([f"**Feed forward:** each token on its own, {d:,}{NB}→{NB}{ff:,}{NB}→{NB}{d:,}, SiLU"],
                            align="left")], pad=0.05, space_after=0.0),
            ]),
            Step("4. 103 quantiles in one pass", "blue", [
                Text("An output network turns each future token into **103 quantiles** for each of its 16 steps: "
                     "the median plus or minus positive steps, so they never cross.", space_after=0.08),
                FanV(h=0.62),
                Text("A second head forecasts the sum, maximum or minimum over the whole horizon.",
                     size=SIZE_H["small"], color=GREY, space_after=0.0),
            ]),
        ],
        footer=[("Group attention across series, quantiles that never cross, and a head for horizon peaks and totals.",
                 SIZE_H["foot"], "bold", INK),
                (f"{n} blocks · width {d:,} · {h} heads · context up to 32,768 steps · up to 1,024 steps per pass",
                 SIZE_H["small"], "normal", GREY),
                ("In the notebooks: last 2,048 days or full monthly history · each window forecast on its own · "
                 "quantiles 0.1 to 0.9 kept", SIZE_H["small"], "normal", GREY)],
    )


SHARES = [1.0, 1.0, 1.45, 1.0]

if __name__ == "__main__":
    for size in SIZES:
        out = Path(f"chronos3_{size}_explainer")
        fig = draw_explainer_h(make(size), SHARES, path=out)
        print("saved", out, fig.get_size_inches())
