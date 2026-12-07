# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Recompute stored fine-tuning results from the command line.

    python scripts/run_finetune.py --model chronos-bolt --strategies zero_shot full --datasets D1 D3
    python scripts/run_finetune.py --model chronos-bolt --strategies all --datasets D1 --quick

Each (strategy, dataset) writes results/forecasts/<ds>/<model>__<strategy>.csv and results/runs/<ds>/<...>.json.
A covariate dataset (D2, D4) is skipped for a model that reads no covariates: its input would be exactly D1's or
D3's, as in Chapter 3.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ch04_finetune.bridge import connect, load_config  # noqa: E402

TWIN = {"D2": "D1", "D4": "D3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strategies", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, default=None, help="training steps (default: the config's, or the model's cap)")
    ap.add_argument("--max-train-rows", type=int, default=None, help="train on the last N rows before validation only")
    ap.add_argument("--tag", default=None, help="suffix of the stored name, e.g. last2y")
    ap.add_argument("--bias-correct", action="store_true", help="also store zero-shot + bias correction")
    ap.add_argument("--lr", type=float, default=None, help="learning rate for every strategy (hyperparameter runs)")
    ap.add_argument("--lora-rank", type=int, default=None, help="LoRA rank r (alpha = 2r)")
    args = ap.parse_args()
    roots = connect(ROOT)
    cfg = load_config(roots.ch4)
    if args.lr is not None:
        cfg["trainer"]["lr"] = {k: args.lr for k in cfg["trainer"]["lr"]}
    if args.lora_rank is not None:
        for s in cfg["strategies"].values():
            if s["kind"] == "lora":
                s.update(r=args.lora_rank, alpha=2 * args.lora_rank)
    from ch04_finetune.adapters import get_adapter
    from ch04_finetune.runner import run

    strategies = list(cfg["strategies"]) if args.strategies == ["all"] else args.strategies
    adapter = get_adapter(args.model, device=args.device).load()
    reads_cov = any(adapter.capabilities()[k] for k in ("past_covariates", "future_covariates"))
    for ds in args.datasets:
        if ds in TWIN and not reads_cov:
            print(f"{ds}: {adapter.name} reads no covariates, so its input equals {TWIN[ds]}'s: skipped")
            continue
        for s in strategies:
            t0 = time.time()
            rec = run(args.model, s, ds, roots, cfg, mode="quick" if args.quick else "full", adapter=adapter,
                      steps=args.steps, tag=args.tag,
                      max_train_rows="config" if args.max_train_rows is None else args.max_train_rows)
            tr, v = rec["train"], rec.get("validation_wql", {})
            loss = (f"validation loss {tr['val_loss_zero_shot']:.4f} -> {tr['best_val_loss']:.4f} "
                    f"(step {tr['best_step']}), " if tr.get("val_loss_zero_shot") is not None else "")
            score = (f"validation score {v['zero_shot']:.4f} -> {v['fine_tuned']:.4f}, " if v else "")
            print(f"== {rec['label']} on {ds}: {loss}{score}kept {rec.get('kept', '?')}, {time.time() - t0:.0f} s",
                  flush=True)
        if args.bias_correct:
            from ch04_finetune.runner import bias_correct

            bias_correct(args.model, ds, roots, cfg, mode="quick" if args.quick else "full", adapter=adapter)


if __name__ == "__main__":
    main()
