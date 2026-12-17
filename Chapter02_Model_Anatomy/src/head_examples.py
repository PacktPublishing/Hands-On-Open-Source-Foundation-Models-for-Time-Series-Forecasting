"""Figure 2.5: draw the worked, synthetic one-hour example from Chapter 2 (no model weights).

From the chapter folder: python src/head_examples.py --out runs/head-example
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t
from book_style import RC, SERIES, INK, INK_2, GRID


def make_figure(output: Path) -> tuple[float, float]:
    """Compare two fully specified laws with equal means and variances."""
    means = np.array([18., 26.])
    weights = np.array([.75, .25])
    within_sd = 1.
    mean = weights @ means
    variance = weights @ (within_sd**2 + (means - mean)**2)
    df = 5
    student = t(df=df, loc=mean, scale=np.sqrt(variance * (df - 2) / df))
    threshold = 25.
    x = np.linspace(9, 32, 600)
    mixture_pdf = norm.pdf(x[:, None], means, within_sd) @ weights
    alerts = (norm.sf(threshold, means, within_sd) @ weights, student.sf(threshold))

    with plt.rc_context(dict(RC, **{'axes.spines.left': False})):
        fig, (law, risk) = plt.subplots(1, 2, figsize=(5.5, 2.1),
                                        gridspec_kw={'width_ratios': [1.55, 1]},
                                        layout='constrained')
        teal, orange = SERIES[0], SERIES[1]
        law.plot(x, mixture_pdf, color=teal, lw=1.4, label='Gaussian mixture')
        law.plot(x, student.pdf(x), color=orange, ls='--', lw=1.4, label='Student-t')
        law.axvspan(threshold, x.max(), color=GRID, alpha=.7, zorder=-1)
        law.axvline(threshold, ls=':', lw=1.1, color=INK)
        law.set(xlim=(10, 31), ylim=(0, .36), xlabel='Next-hour oil temperature (°C)',
                ylabel='Density (per °C)', xticks=[10,15,20,25,30], yticks=[0,.1,.2,.3])
        law.set_title('Two predictive densities, same mean and variance', loc='left', fontsize=7.5)
        law.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1,
                   loc='upper right', fontsize=7, handlelength=2.3)
        risk.barh([1, 0], 100*np.array(alerts), color=[teal, orange], height=.44, zorder=3)
        for y, value in zip([1, 0], alerts):
            risk.text(100*value+.65, y, f'{100*value:.1f}%', va='center', fontsize=7.5, zorder=5,
                      bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .6})
        risk.axvline(10, color=INK, ls=':', lw=1.1, zorder=4)
        risk.text(10.45, 1.61, '10% review rule', ha='left', va='center', fontsize=7)
        risk.set(xlim=(0, 27.4), ylim=(-.61, 1.88), xlabel='Probability above 25 °C (%)',
                 xticks=[0, 10, 20], yticks=[1, 0], yticklabels=['Mixture', 'Student-t'])
        risk.set_title('Chance of exceeding 25 °C', loc='left', fontsize=7.5)
        risk.tick_params(axis='y', length=0)
        output.mkdir(exist_ok=True, parents=True)
        for ext in ('pdf', 'png'):
            fig.savefig(output / f'head_choices.{ext}', dpi=300)
        plt.close(fig)
    return tuple(map(float, alerts))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'runs' / 'head-example')
    values = make_figure(cli.parse_args().out)
    print(f'P(Y > 25 °C) for Gaussian mixture: {values[0]:.8f}; Student-t: {values[1]:.8f}')
