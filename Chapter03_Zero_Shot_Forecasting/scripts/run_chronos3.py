"""Run the Chronos-3 bonus from the command line (bonus/chronos3/ notebooks call the same function).

    python scripts/run_chronos3.py                                  # all five sizes on D1 to D4
    python scripts/run_chronos3.py --bonus                          # all five sizes on B1 and B2
    python scripts/run_chronos3.py --models chronos3-small --smoke  # fixed origin, two horizons only

Forecasts and run logs go to results/bonus_chronos3/; the chapter's own results are not touched.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ch03_zeroshot.chronos3_bonus import KEYS, run_model  # noqa: E402
from ch03_zeroshot.data import BONUS, MAIN  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="*", default=KEYS)
p.add_argument("--datasets", nargs="*", default=MAIN)
p.add_argument("--bonus", action="store_true", help="run B1 and B2 instead")
p.add_argument("--smoke", action="store_true")
p.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
a = p.parse_args()
if a.device is None:
    import torch
    a.device = "cuda" if torch.cuda.is_available() else "cpu"
datasets = BONUS if a.bonus else a.datasets
failed = []
for k in a.models:
    t = time.perf_counter()
    print(f"=== {k}", flush=True)
    try:
        run_model(k, datasets, ROOT, smoke=a.smoke, device=a.device, verbose=True)
    except Exception:
        traceback.print_exc()
        failed.append(k)
    print(f"=== {k} done in {time.perf_counter() - t:.0f} s", flush=True)
print("FAILED:", failed or "none")
