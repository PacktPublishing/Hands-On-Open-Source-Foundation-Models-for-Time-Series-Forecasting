"""Redraw the eight figures of Chapter 2 from the stored results, without loading any model.

Run from the chapter folder:
    python src/make_figures.py --out runs/figures
The shipped figures in figures/ were made with --out figures.
"""
import argparse
from pathlib import Path

import anatomy_figure        # Figure 2.1
import model_timeline        # Figure 2.2
import patch_lab             # Figure 2.3
import transformer_block     # Figure 2.4
import head_examples         # Figure 2.5
import path_dependence       # Figure 2.6
import attention_figure      # Figure 2.7
import compare_heads         # Figure 2.8

ROOT = Path(__file__).resolve().parents[1]


def make_all(out):
    import numpy as np

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    anatomy_figure.main(out)
    model_timeline.main(out)
    context, _ = patch_lab.context(ROOT / "data/ETTh1.csv")
    with np.load(ROOT / "results/moirai/embeddings.npz", allow_pickle=False) as saved:
        patch_lab.draw(context, {k: saved[k] for k in saved}, out)
    transformer_block.main(out)
    head_examples.make_figure(out)
    path_dependence.make_figure(out)
    attention_figure.plot_attention(out)
    compare_heads.compare(out)
    print("Wrote", ", ".join(sorted(p.name for p in out.glob("*.pdf"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/figures")
    make_all(parser.parse_args().out)
