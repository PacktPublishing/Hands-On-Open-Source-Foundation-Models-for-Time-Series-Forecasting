"""Chapter 4, Listing 4.1: fine-tune Chronos-Bolt on daily temperature (D1) under the leakage-safe protocol.

Run from the chapter folder in the env-ft-core environment (about a minute on a CPU; Chapter 3's folder must
sit beside this one):
    .venv-ft-core/bin/python chapter_listings/first_fine_tune.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ch04_finetune.bridge import connect, load_config  # noqa: E402

roots = connect(ROOT)                   # finds Chapter 3, checks its data, adds its code to the path
from ch04_finetune.runner import run  # noqa: E402  (imports Chapter 3's code, so it comes after connect)
cfg = load_config(ROOT)                 # protocol, trainer and strategy settings (configs/finetune.yaml)

# every weight trains (strategy "full"); 30 steps and two horizons make this a quick check
rec = run("chronos-bolt", "full", "D1", roots, cfg, mode="quick", steps=30, log=lambda *a: None)

t, v = rec["train"], rec["validation_wql"]
print("training rows:", rec["protocol"]["training rows"])
print("validation   :", rec["protocol"]["validation"])
print(f"best step {t['best_step']} of {t['steps_run']}, {t['seconds']} s")
print(f"validation WQL {v['zero_shot']:.4f} -> {v['fine_tuned']:.4f}: {rec['kept']}")
