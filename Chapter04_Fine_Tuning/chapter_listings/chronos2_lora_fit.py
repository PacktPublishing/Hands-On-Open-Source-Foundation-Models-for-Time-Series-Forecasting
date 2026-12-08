"""Chapter 4, extra example (not printed in the chapter): LoRA fine-tuning of Chronos-2 with its own fit method.

Run from the chapter folder in the env-ft-core environment (a few minutes on a CPU):
    .venv-ft-core/bin/python chapter_listings/chronos2_lora_fit.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline

ROOT3 = Path(__file__).resolve().parents[2] / "Chapter03_Zero_Shot_Forecasting"
y = pd.read_csv(ROOT3 / "input_timeseries" / "D1.csv", index_col=0, parse_dates=True)["temp"]
y = y[y.index < "2025-07-08"].to_numpy(np.float32)       # rows before the cut (first test day) only

val = y[-150:]                                            # five 30-day validation windows
train = y[:-150][-4500:]                                  # at most 4,500 training rows, before validation
val_inputs = [{"target": y[-150 - 512 + 30 * k: -150 + 30 * (k + 1) or None]} for k in range(5)]

pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
tuned = pipe.fit(
    [{"target": train}], prediction_length=30, validation_inputs=val_inputs,
    finetune_mode="lora", learning_rate=1e-5,             # Amazon's recommended rate for LoRA
    num_steps=20, batch_size=16, context_length=512, output_dir="checkpoints/listing_4_2",
    eval_steps=10, save_steps=10, logging_steps=10, disable_tqdm=True)

q = tuned.predict([{"target": y[-512:]}], prediction_length=7)[0]   # (1, 21 quantiles, 7 steps)
print("next 7 days, median (°C):", np.round(q[0, 10].numpy(), 1))
sys.exit(0)
