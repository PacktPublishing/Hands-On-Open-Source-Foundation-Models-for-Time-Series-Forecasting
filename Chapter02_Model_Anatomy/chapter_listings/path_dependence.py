"""Chapter 2, section "Sample paths and the chance of crossing a threshold": the same 128 Chronos sample paths before and after sorting each hour.

Run from the chapter folder in any environment with NumPy, for example requirements-inspect.txt:
    python chapter_listings/path_dependence.py
"""
import numpy as np

paths = np.load("results/chronos/samples.npy")   # (128 paths, 12 hours)
aligned = np.sort(paths, axis=0)                 # sort each hour separately
for x in (paths, aligned):
    print((x > 10).any(axis=1).sum(),            # paths above 10 degrees at any hour
          np.quantile(x, 0.9, axis=0)[:3].round(3))
