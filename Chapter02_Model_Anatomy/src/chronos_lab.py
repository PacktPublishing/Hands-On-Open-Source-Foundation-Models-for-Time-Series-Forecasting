"""Trace the original Chronos-T5-Small checkpoint on the ETTh1 oil-temperature series.

Run from the chapter folder: python src/chronos_lab.py
Use --checkpoint-dir to read a previously downloaded, hash-checked snapshot.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = "amazon/chronos-t5-small"
REVISION = "a971ba21945c4f1796b17a91fe69214b5f4ad472"
DATA_HASH = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
CHECKPOINT_HASHES = {
    "config.json": "76b7445a93491851e434733a138b67e26eda4375f83e08f80a07383c6b3f571a",
    "generation_config.json": "8f6833851ce53496a43ef87a975c766f7a3049e2d598ecef609a526ca6308534",
    "model.safetensors": "9c8b6fde5300f72b01c173153bf9288fa0a200614275bf0585071ad71a6a3d43",
}
ORIGIN, CONTEXT, HORIZON, SAMPLES, SEED = 11520, 128, 12, 128, 20261120


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_snapshot(checkpoint_dir):
    from chronos import ChronosPipeline
    from huggingface_hub import snapshot_download
    import torch

    if checkpoint_dir is None:
        checkpoint_dir = snapshot_download(MODEL, revision=REVISION,
                                           allow_patterns=list(CHECKPOINT_HASHES))
    for filename, expected in CHECKPOINT_HASHES.items():
        if file_hash(Path(checkpoint_dir) / filename) != expected:
            raise ValueError(f"Checkpoint checksum failed for {filename}")
    pipeline = ChronosPipeline.from_pretrained(
        str(checkpoint_dir), local_files_only=True, device_map="cpu",
        torch_dtype=torch.float32, attn_implementation="eager",
    )
    pipeline.model.eval()
    return pipeline


def load_window():
    path = ROOT / "data/ETTh1.csv"
    if file_hash(path) != DATA_HASH:
        raise ValueError("Unexpected ETTh1 checksum")
    frame = pd.read_csv(path, parse_dates=["date"])
    if not frame.date.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Expected regular hourly observations")
    past = frame.iloc[ORIGIN - CONTEXT:ORIGIN].copy()
    future = frame.iloc[ORIGIN:ORIGIN + HORIZON].copy()
    if not np.isfinite(past.OT).all() or len(future) != HORIZON:
        raise ValueError("Invalid teaching window")
    return past, future


def trace_context(pipeline, past):
    """Tokenize real context, decode numerical tokens and check the scale and bin width."""
    import torch

    x = torch.as_tensor(past.OT.to_numpy(), dtype=torch.float32).unsqueeze(0)
    ids, mask, scale = pipeline.tokenizer.context_input_transform(x)
    n = x.shape[-1]
    if ids.shape != (1, n + 1) or ids[0, -1].item() != pipeline.tokenizer.config.eos_token_id:
        raise ValueError("Unexpected checkpoint token layout")
    torch.testing.assert_close(scale, x.abs().mean(-1))
    decoded = pipeline.tokenizer.output_transform(ids[:, None, :n], scale)[0, 0]
    center_width = float(pipeline.tokenizer.centers[1] - pipeline.tokenizer.centers[0])
    trace = pd.DataFrame({
        "position": np.arange(n), "timestamp": past.date.to_numpy(),
        "ot_c": x[0].numpy(), "scaled": (x[0] / scale[0]).numpy(),
        "token_id": ids[0, :n].numpy(), "keep": mask[0, :n].numpy(),
        "decoded_c": decoded.numpy(), "error_c": (decoded - x[0]).numpy(),
    })
    return x, ids, mask, trace, scale.item(), center_width


def extract_attention(pipeline, ids, mask):
    """First and last encoder blocks, head 0; retain the complete EOS row/column."""
    encoder = pipeline.model.model.get_encoder()
    output = encoder(input_ids=ids, attention_mask=mask,
                     output_attentions=True, return_dict=True)
    attention = output.attentions
    indices = [0, len(attention) - 1]
    selected = np.stack([attention[i][0, 0].float().cpu().numpy() for i in indices])
    if not np.isfinite(selected).all() or np.any(selected < 0):
        raise ValueError("Invalid attention matrix")
    np.testing.assert_allclose(selected.sum(-1), 1, rtol=0, atol=2e-5)
    return selected, indices, int(attention[0].shape[1])


def plot_attention(selected, layers, directory):
    """Draw Figure 2.7 for this run with the book's style (src/attention_figure.py)."""
    from attention_figure import draw
    draw(selected, layers, directory)


def run(directory: Path, checkpoint_dir=None):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    started = perf_counter()
    past, future = load_window()
    pipeline = load_snapshot(checkpoint_dir)
    with torch.inference_mode():
        x, ids, mask, trace, scale, width = trace_context(pipeline, past)
        selected, layers, heads = extract_attention(pipeline, ids, mask)
        # Sampling sees precisely x; future enters only the exported comparison table.
        samples = pipeline.predict(x, prediction_length=HORIZON, num_samples=SAMPLES,
                                   temperature=1.0, top_k=50, top_p=1.0)[0].float().cpu().numpy()
    if samples.shape != (SAMPLES, HORIZON) or not np.isfinite(samples).all():
        raise ValueError("Invalid sample output")
    directory.mkdir(parents=True, exist_ok=False)
    trace.to_csv(directory / "token_trace.csv", index=False)
    np.save(directory / "samples.npy", samples, allow_pickle=False)
    np.savez_compressed(directory / "attention.npz", weights=selected, layers_zero_based=layers,
                        head_zero_based=0, tokens=ids.numpy()[0], mask=mask.numpy()[0])
    q10, q50, q90 = np.quantile(samples, [.1, .5, .9], axis=0, method="linear")
    pd.DataFrame({"lead": np.arange(1, HORIZON + 1), "timestamp": future.date.to_numpy(),
                  "actual_c": future.OT.to_numpy(), "q10": q10, "q50": q50, "q90": q90
                  }).to_csv(directory / "quantiles.csv", index=False)
    plot_attention(selected, layers, directory)
    summary = {
        "model_id": MODEL, "revision": REVISION, "file_sha256": CHECKPOINT_HASHES,
        "source": f"https://huggingface.co/{MODEL}/tree/{REVISION}", "checkpoint_license": "Apache-2.0",
        "data_sha256": DATA_HASH, "target": "OT", "units": "degrees Celsius", "seed": SEED,
        "exclusive_origin": ORIGIN, "last_input_timestamp": str(past.date.iloc[-1]),
        "first_forecast_timestamp": str(future.date.iloc[0]), "context_length": CONTEXT,
        "sample_count": SAMPLES, "horizon": HORIZON, "temperature": 1.0, "top_k": 50, "top_p": 1.0,
        "model_input": "single historical target, no future values, pretrained weights frozen",
        "mean_absolute_scale": scale, "numerical_grid_spacing_normalized": width,
        "numerical_grid_spacing_c": scale * width, "max_abs_reconstruction_error_c": float(trace.error_c.abs().max()),
        "encoder_shape_per_layer": [1, heads, int(ids.shape[1]), int(ids.shape[1])],
        "encoder_block_indices_zero_based": layers, "head_index_zero_based": 0,
        "mean_weight_to_later_observed_keys": [
            float(np.triu(a[:CONTEXT, :CONTEXT], k=1).sum() / CONTEXT) for a in selected],
        "EOS_token_id": int(ids[0, -1]), "quantiles": "marginal sample quantiles, linear interpolation",
        "pretraining_overlap_with_ETTh1": "unknown", "device": "CPU float32", "threads": 2,
        "environment": {p: version(p) for p in ("torch", "transformers", "chronos-forecasting",
                                               "huggingface-hub", "numpy", "pandas", "matplotlib")},
        "python": platform.python_version(), "completed_utc": datetime.now(timezone.utc).isoformat(),
        "local_elapsed_seconds_including_load_and_plot": round(perf_counter() - started, 3),
    }
    (directory / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {directory}; mean absolute scale {scale:.4f}; {SAMPLES} paths × {HORIZON} hours")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="Pinned local Hugging Face snapshot")
    parser.add_argument("--output-dir", type=Path, help="New directory for these outputs")
    args = parser.parse_args()
    destination = args.output_dir or ROOT / "runs" / ("chronos_" + uuid4().hex[:10])
    if destination.exists():
        parser.error("Choose a new output directory so previous results are preserved.")
    run(destination, args.checkpoint_dir)


if __name__ == "__main__":
    main()
