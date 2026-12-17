"""Figure 2.3: inspect Moirai-1.0-R-small's input projection on Chapter 1's first ETTh1 forecast origin.

Run without arguments to redraw the figure from the saved input embeddings.
Pass --weights PATH to recompute them with the pinned, 55 MB safetensors file.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIZES = (8, 16, 32, 64, 128)
ORIGIN, LENGTH = 11520, 128
DATA_HASH = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
MODEL_HASH = "eaafeb166a3dfcf5728ab52a9ccc5392a23333b42a41a14e5528089ece3ef377"
REVISION = "f5bd5d01f0d67de856107d43abdd637380aae0a3"
MODEL_URL = f"https://huggingface.co/Salesforce/moirai-1.0-R-small/resolve/{REVISION}/model.safetensors"
CODE_REV = "cfd46d4510ed8896f263116f32928eede05b0a75"


def context(data_path):
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("ETTh1 CSV checksum differs from the specified chapter file.")
    data = pd.read_csv(data_path, parse_dates=["date"])
    observed = data.iloc[ORIGIN - LENGTH:ORIGIN]
    if len(observed) != LENGTH or not observed.date.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Expected 128 consecutive hourly observations.")
    values = observed.OT.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("This worked example requires fully observed OT values.")
    return values, observed


def project_context(values, weights):
    """Apply the checkpoint's learned input projection for each allowed patch size.

    In this one-complete-series case the packed scaler reduces to sample mean
    and variance, with the upstream minimum-scale term added to the variance.
    """
    from safetensors.numpy import load_file

    if hashlib.sha256(weights.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError(f"Expected the checkpoint from {MODEL_URL}")
    tensors = load_file(str(weights))
    w, b = tensors["in_proj.weight"], tensors["in_proj.bias"]
    if w.shape != (5, 384, 128) or b.shape != (5, 384):
        raise ValueError("Unexpected Moirai projection dimensions.")
    mean = np.float32(values.mean(dtype=np.float64))
    scale = np.float32(np.sqrt(values.var(dtype=np.float64, ddof=1) + 1e-5))
    scaled = (values - mean) / scale
    embeddings = {}
    for index, size in enumerate(SIZES):
        patches = scaled.reshape(-1, size)
        assert np.array_equal(patches.ravel(), scaled)
        embeddings[f"p{size}"] = patches @ w[index, :, :size].T + b[index]
    return embeddings


def draw(values, embeddings, output_dir):
    """Trace, patch boundaries, then learned coordinates of the final two patches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from book_style import RC, SERIES, INK, INK_2, GRID, BLUE_LIGHT
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(5.5, 2.8), layout="constrained")
        gs = fig.add_gridspec(3, 1, height_ratios=(2, 0.9, 1.4))
        ax = fig.add_subplot(gs[0])
        hours = np.arange(1 - len(values), 1)  # T is the last observed hour.
        ax.plot(hours, values, color=SERIES[0], linewidth=1.1)
        ax.set(xlim=(hours[0] - .5, hours[-1] + .5), ylabel="Oil temp. (°C)")
        ax.set_title("The 128-hour context of oil temperature", loc="left", fontsize=7.5)
        ax.tick_params(axis="x", labelbottom=False)
        ax.grid(color=GRID, lw=0.5)

        cut = fig.add_subplot(gs[1], sharex=ax)
        cut.spines[["left", "bottom"]].set_visible(False)
        for row, p in enumerate((32, 8)):
            for i in range(LENGTH // p):
                cut.add_patch(Rectangle((hours[i*p] - .5, row-.32), p, .64,
                                        facecolor=(SERIES[0], BLUE_LIGHT)[i % 2],
                                        edgecolor="white", linewidth=.5))
        cut.set(ylim=(-.55, 1.55), yticks=[0, 1], yticklabels=["32 h", "8 h"],
                xticks=[hours[0], -96, -64, -32, 0],
                xlabel="Hours relative to forecast origin (0 = last observation)")
        cut.tick_params(axis="y", length=0)

        coord = fig.add_subplot(gs[2])
        for p, marker, color in ((8, "o", SERIES[0]), (32, "s", SERIES[1])):
            vector = embeddings[f"p{p}"][-1, :8]
            shift = -.08 if p == 8 else .08
            coord.scatter(np.arange(1, 9) + shift, vector, marker=marker, s=16,
                          color=color, label=f"{p}-hour patch", zorder=3)
        coord.axhline(0, color=INK_2, lw=.5)
        coord.set_title("The last patch after the learned input projection", loc="left", fontsize=7.5)
        coord.set(xlim=(.55, 8.45), xticks=range(1, 9),
                  xlabel="Hidden coordinate (first 8 of 384)", ylabel="Activation")
        lower, upper = coord.get_ylim()
        coord.set_ylim(lower, upper + 0.55 * (upper - lower))
        coord.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.98), fontsize=7, borderaxespad=0)
        for ext in ("pdf", "png"):
            fig.savefig(output_dir / f"patches.{ext}", dpi=300)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/ETTh1.csv")
    parser.add_argument("--weights", type=Path, help=f"Optional pinned weights: {MODEL_URL}")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/patches")
    args = parser.parse_args(argv)
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose a new or empty --output-dir.")
    out.mkdir(parents=True, exist_ok=True)
    values, observed = context(args.data)
    if args.weights:
        vectors = project_context(values, args.weights)
        np.savez_compressed(out / "embeddings.npz", **vectors)
        mode = "recomputed from checkpoint input projection"
    else:
        with np.load(ROOT / "results/moirai/embeddings.npz", allow_pickle=False) as saved:
            vectors = {k: saved[k] for k in saved}
        mode = "replayed saved input embeddings"
    for size in SIZES:
        arr = vectors[f"p{size}"]
        if arr.shape != (LENGTH // size, 384) or not np.isfinite(arr).all():
            raise ValueError(f"Unexpected embeddings for patch size {size}.")
    manifest = {"context_start": str(observed.date.iloc[0]), "context_end": str(observed.date.iloc[-1]),
                "origin_exclusive": ORIGIN, "target": "OT", "history": LENGTH, "mode": mode,
                "sha256_data": DATA_HASH, "checkpoint_url": MODEL_URL, "checkpoint_sha256": MODEL_HASH,
                "uni2ts_revision": CODE_REV, "hidden_width": 384, "patch_sizes": list(SIZES),
                "context_mean": float(values.mean(dtype=np.float64)),
                "scope": "learned input embedding only, one fully observed variate; no forecast"}
    (out / "patch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    draw(values, vectors, out)
    print(mode, "| shapes:", [x.shape for x in vectors.values()])


if __name__ == "__main__":
    main()
