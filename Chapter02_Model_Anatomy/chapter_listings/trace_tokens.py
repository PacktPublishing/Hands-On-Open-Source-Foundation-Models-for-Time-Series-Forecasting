"""Chapter 2, section "Tracing the tokeniser from readings to token IDs": the Chronos-T5-Small tokeniser applied to the 128-hour ETTh1 context.

Run from the chapter folder in env-core or requirements-chronos.txt (downloads the checkpoint once):
    python chapter_listings/trace_tokens.py
"""
import sys, torch, numpy as np
sys.path.insert(0, "src")
from chronos_lab import load_snapshot, load_window
pipeline = load_snapshot(None)
past, future = load_window()  # future is for plotting only
x = torch.tensor(past.OT.to_numpy(), dtype=torch.float32)[None, :]
ids, keep, scale = pipeline.tokenizer.context_input_transform(x)
print(x.shape, ids.shape, scale.item())
print(ids[0, -2:].tolist())  # final data token, then EOS
