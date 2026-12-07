# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Forgetting, WiSE-FT, replay and the global model (Notebook 10 and B10), from the command line.

    python scripts/run_robust.py --train D1 --strategy full --wise --score-on D3 B1 B2
    python scripts/run_robust.py --train D1 --strategy full --replay D3 B1 B2 --share 0.25 --score-on D3 B1 B2
    python scripts/run_robust.py --train D1 D3 B1 B2 --strategy full --name chronos-bolt__global
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ch04_finetune.bridge import connect, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos-bolt")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--strategy", default="full")
    ap.add_argument("--wise", action="store_true")
    ap.add_argument("--score-on", nargs="*", default=[])
    ap.add_argument("--replay", nargs="*", default=None)
    ap.add_argument("--share", type=float, default=0.25)
    ap.add_argument("--name", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    roots = connect(ROOT)
    cfg = load_config(roots.ch4)
    from ch04_finetune.robust import run_robust

    rec = run_robust(args.model, args.train, roots, cfg, strategy=args.strategy, name=args.name, wise=args.wise,
                     score_on=args.score_on, replay=(args.replay, args.share) if args.replay else None,
                     mode="quick" if args.quick else "full")
    print(f"== {rec['label']}: best validation loss {rec['train']['best_val_loss']:.4f} at step "
          f"{rec['train']['best_step']}" + (f", WiSE-FT alpha {rec['wise_ft']['chosen_alpha']}" if 'wise_ft' in rec else ""))


if __name__ == "__main__":
    main()
