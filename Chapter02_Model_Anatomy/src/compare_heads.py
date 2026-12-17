"""Figure 2.8: compare Chronos-T5-Small and Lag-Llama from the two models' retained forecast samples.

Run from the chapter folder: python src/compare_heads.py --out runs/comparison
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
from book_style import RC, SERIES, INK, INK_2, GRID
COLORS = (SERIES[0], SERIES[1])
MODELS = (("chronos", "Chronos-T5-Small"), ("lag", "Lag-Llama"))
ORIGIN, HORIZON = 11520, 12


@matplotlib.rc_context(RC)
def compare(output, result_root=ROOT / "results"):
    data_path = ROOT / "data" / "ETTh1.csv"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066":
        raise ValueError("ETTh1 differs from the source used in the chapter")
    frame = pd.read_csv(data_path, parse_dates=["date"])
    window = frame.iloc[ORIGIN:ORIGIN + HORIZON]
    lead = np.arange(1, HORIZON + 1)
    records, ensembles = [], []
    for key, name in MODELS:
        folder = Path(result_root) / key
        samples = np.load(folder / "samples.npy", allow_pickle=False)
        if samples.shape != (128, 12) or not np.isfinite(samples).all():
            raise ValueError(f"Invalid samples for {name}")
        report = pd.read_csv(folder / "quantiles.csv", parse_dates=["timestamp"])
        np.testing.assert_array_equal(report.timestamp.to_numpy(), window.date.to_numpy())
        q = np.quantile(samples, [.1, .5, .9], axis=0)
        np.testing.assert_allclose(q.T, report[["q10", "q50", "q90"]], rtol=1e-6)
        ensembles.append(samples)
        records.append(pd.DataFrame(dict(model=name, lead=lead, timestamp=window.date,
                                         actual=window.OT, q10=q[0], q50=q[1], q90=q[2])))
    # One row: both 12-hour bands on one temperature scale, then both sets of midnight draws as distributions.
    fig, (band, cdfax) = plt.subplots(1, 2, figsize=(5.5, 2.15), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.15, 1]})
    for results, (_, name), color in zip(records, MODELS, COLORS):
        band.fill_between(lead, results.q10, results.q90, color=color, alpha=.18, lw=0)
        band.plot(lead, results.q50, color=color, lw=1.4, label=f"{name} median, 10th\u201390th band")
    band.plot(lead, records[0].actual, "o--", lw=0.9, ms=2.5, color=INK, label="Observed later")
    band.set(xlabel="Forecast lead (hours)", ylabel="Oil temperature (\u00b0C)", xticks=[1, 3, 6, 9, 12])
    band.grid(color=GRID, lw=0.5)
    band.legend(fontsize=6.6, loc="upper left", frameon=False, handlelength=1.6)
    band.set_ylim(top=band.get_ylim()[1] + 1.0)
    first = json.loads((Path(result_root) / "lag/first_step.json").read_text())
    support = np.linspace(min(a[:, 0].min() for a in ensembles) - .25,
                          max(a[:, 0].max() for a in ensembles) + .25, 450)
    for samples, (_, name), color in zip(ensembles, MODELS, COLORS):
        values = np.sort(samples[:, 0])
        cdfax.step(np.r_[support[0], values, support[-1]], np.r_[0, np.arange(1, len(values)+1)/len(values), 1],
                   where="post", color=color, lw=1.2, label={"Chronos-T5-Small": "Chronos-T5 draws"}.get(name, f"{name} draws"))
    cdf = student_t.cdf(support, df=first["df"], loc=first["loc"], scale=first["scale"])
    cdfax.plot(support, cdf, "--", color=INK, lw=0.9, label="Student-t")
    for prob in [.1, .5, .9]:
        cdfax.axhline(prob, color=INK_2, ls=":", lw=.6, zorder=0)
    cdfax.set(xlabel="Oil temperature at midnight (\u00b0C)", ylabel="Cumulative probability",
              xlim=[support[0], support[-1]], ylim=[-.02, 1.02], yticks=[0, .1, .5, .9, 1])
    cdfax.legend(frameon=False, fontsize=6.6, loc="lower right", handlelength=1.0, handletextpad=0.4, borderaxespad=0.2, bbox_to_anchor=(1.02, 0.1))
    dest = Path(output)
    dest.mkdir(exist_ok=True, parents=True)
    for ext in ["pdf", "png"]:
        fig.savefig(dest / f"head_comparison.{ext}", dpi=300)
    plt.close(fig)
    pd.concat(records).to_csv(dest / "head_comparison.csv", index=False)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/comparison")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    records = compare(args.out, args.results)
    for record in records:
        print(record.iloc[[0, -1]].to_string(index=False))
