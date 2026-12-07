# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Adaptation without training: context adaptation (S1a) and residual covariate adapters (S7b).

    python scripts/run_adapt.py --what context --model chronos-bolt --datasets D1 D3
    python scripts/run_adapt.py --what residual --model chronos-bolt --datasets D2 D4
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
    ap.add_argument("--what", choices=["context", "residual"], required=True)
    ap.add_argument("--model", default="chronos-bolt")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    roots = connect(ROOT)
    cfg = load_config(roots.ch4)
    from ch04_finetune.adapters import get_adapter

    adapter = get_adapter(args.model).load()
    for ds in args.datasets:
        if args.what == "context":
            from ch04_finetune.runner import context_adapt

            context_adapt(args.model, ds, roots, cfg, mode="quick" if args.quick else "full", adapter=adapter)
        else:
            from ch04_finetune.residual import run_residual

            run_residual(args.model, ds, roots, cfg, mode="quick" if args.quick else "full", adapter=adapter)


if __name__ == "__main__":
    main()
