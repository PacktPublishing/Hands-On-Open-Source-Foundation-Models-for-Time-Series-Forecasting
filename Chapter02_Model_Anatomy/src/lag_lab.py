"""Inspect the official Lag-Llama Student-t head on one ETTh1 forecast origin.

Run from the chapter root: python src/lag_lab.py
The checkpoint is fetched once; offline runs may supply --checkpoint PATH.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import t
import torch
from gluonts.dataset.common import ListDataset
from gluonts.torch.distributions import StudentTOutput
from gluonts.torch.modules.loss import NegativeLogLikelihood
from lag_llama.gluon.estimator import LagLlamaEstimator

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "time-series-foundation-models/Lag-Llama"
MODEL_REVISION = "72dcfc29da106acfe38250a60f4ae29d1e56a3d9"
SOURCE_REVISION = "df7531a83a19b3c6a0222d703ca9bf59ef7a6ab9"
CKPT_HASH = "b5a5c4b8a0cfe9b81bdac35ed5d88b5033cd119b5206c28e9cd67c4b45fb2c96"
DATA_HASH = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
CONTEXT, ORIGIN, HORIZON, SAMPLES = 128, 11520, 12, 128
SAMPLE_BATCH, SEED = 16, 20261120


def check_file(path, expected_hash):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_hash:
        raise ValueError(f"SHA256 mismatch for {path}: {digest}")


def checkpoint_path(explicit):
    if explicit is not None:
        check_file(explicit, CKPT_HASH)
        return explicit
    target = Path.home() / ".cache" / "packt-tsfm" / MODEL_REVISION / "lag-llama.ckpt"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/lag-llama.ckpt"
            urllib.request.urlretrieve(url, partial)
            check_file(partial, CKPT_HASH)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    check_file(target, CKPT_HASH)
    return target


def inspect(checkpoint, data):
    check_file(data, DATA_HASH)
    df = pd.read_csv(data, parse_dates=["date"])
    history = df.iloc[ORIGIN - CONTEXT : ORIGIN]
    origin_time = history.date.iloc[-1] + pd.Timedelta(hours=1)
    dates = pd.date_range(origin_time, periods=HORIZON, freq="h")
    if not history.date.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("History must be hourly")
    target = history.OT.to_numpy(dtype=np.float32)
    if not np.isfinite(target).all():
        raise ValueError("This worked example requires 128 finite observations")

    with torch.serialization.safe_globals([NegativeLogLikelihood, StudentTOutput, set]):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = weights["hyper_parameters"]["model_kwargs"]
    estimator = LagLlamaEstimator(
        prediction_length=HORIZON,
        context_length=CONTEXT,
        input_size=cfg["input_size"],
        n_layer=cfg["n_layer"],
        n_embd_per_head=cfg["n_embd_per_head"],
        n_head=cfg["n_head"],
        max_context_length=cfg["max_context_length"],
        scaling=cfg["scaling"],
        time_feat=cfg["time_feat"],
        rope_scaling=cfg["rope_scaling"],
        num_parallel_samples=SAMPLE_BATCH,
        batch_size=1,
        device=torch.device("cpu"),
    )
    if list(cfg["lags_seq"]) != list(estimator.lags_seq):
        raise ValueError("Estimator lags differ from checkpoint lags")
    module = estimator.create_lightning_module(use_kv_cache=True).eval()
    module.load_state_dict(weights["state_dict"], strict=True)

    # Supply the observed history alone. The upstream splitter pads unavailable
    # lag offsets and builds both observed-value indicators and calendar features.
    dataset = ListDataset([{"start": history.date.iloc[0], "target": target}], freq="h")
    transform = estimator.create_transformation() + estimator._create_instance_splitter(
        module, "test"
    )
    batch = next(iter(transform.apply(dataset, is_train=False)))
    inputs = {
        name: torch.as_tensor(batch[name], dtype=torch.float32).unsqueeze(0)
        for name in (
            "past_target",
            "past_observed_values",
            "past_time_feat",
            "future_time_feat",
        )
    }
    pad = max(estimator.lags_seq)
    obs = inputs["past_observed_values"][0]
    assert len(obs) == CONTEXT + pad and obs.sum() == CONTEXT
    assert torch.all(obs[:pad] == 0) and torch.all(obs[pad:] == 1)
    assert torch.all(inputs["past_target"][0, :pad] == 0)
    np.testing.assert_array_equal(inputs["past_target"][0, -CONTEXT:].numpy(), target)
    assert batch["forecast_start"].start_time == origin_time

    # The first call to the trained head precedes any simulated future values.
    # Convert the standardized Student-t location and scale to the target units.
    first = {}

    def capture_first(_model, _inputs, output):
        if first:
            return
        (df_t, mu, sigma), center, spread = output
        first.update(
            df=float(df_t[0, -1]),
            loc=float(center[0, 0] + spread[0, 0] * mu[0, -1]),
            scale=float(spread[0, 0] * sigma[0, -1]),
            scaler_center=float(center[0, 0]),
            scaler_spread=float(spread[0, 0]),
        )

    handle = module.model.register_forward_hook(capture_first)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    try:
        with torch.inference_mode():
            batches = [
                module(**inputs)[0].cpu().numpy()
                for _ in range(SAMPLES // SAMPLE_BATCH)
            ]
    finally:
        handle.remove()
    samples = np.concatenate(batches, axis=0)
    if samples.shape != (SAMPLES, HORIZON) or not np.isfinite(samples).all():
        raise ValueError("Invalid predictive samples")
    assert first["df"] > 2 and first["scale"] > 0
    for label, prob in [("q10", 0.1), ("q50", 0.5), ("q90", 0.9)]:
        first["analytic_" + label] = float(
            t.ppf(prob, first["df"], loc=first["loc"], scale=first["scale"])
        )
    quantiles = pd.DataFrame(
        np.quantile(samples, [0.1, 0.5, 0.9], axis=0).T, columns=["q10", "q50", "q90"]
    )
    quantiles.insert(0, "timestamp", dates)
    quantiles.insert(0, "horizon", np.arange(1, HORIZON + 1))
    manifest = {
        "status": "executed",
        "model": MODEL_ID,
        "checkpoint_revision": MODEL_REVISION,
        "checkpoint_sha256": CKPT_HASH,
        "implementation_revision": SOURCE_REVISION,
        "target": "ETTh1 OT",
        "data_sha256": DATA_HASH,
        "horizon": HORIZON,
        "observed_context": CONTEXT,
        "origin_index_exclusive": ORIGIN,
        "first_forecast_timestamp": str(origin_time),
        "checkpoint_training_context": cfg["context_length"],
        "forecast_samples": SAMPLES,
        "draws_per_batch": SAMPLE_BATCH,
        "seed": SEED,
        "cpu_threads": 2,
        "device": "cpu",
        "use_kv_cache": True,
        "single_pass_sampling": False,
        "scaling": cfg["scaling"],
        "rope_scaling": cfg["rope_scaling"],
        "number_of_lag_offsets": len(estimator.lags_seq),
        "leading_zero_pads_masked_in_scale": pad,
        "calendar_features": bool(cfg["time_feat"]),
        "quantile_method": "NumPy linear empirical quantiles over 128 paths",
        "implementation_url": "https://github.com/time-series-foundation-models/lag-llama/tree/"
        + SOURCE_REVISION,
        "python": sys.version.split()[0],
        "packages": {
            n: version(n)
            for n in [
                "torch",
                "gluonts",
                "lag-llama",
                "lightning",
                "pytorch-lightning",
                "numpy",
                "pandas",
                "scipy",
                "torchmetrics",
                "pydantic",
            ]
        },
    }
    return samples, quantiles, first, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ETTh1.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "runs"
        / ("lag_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")),
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be new or empty")
    samples, quantiles, first, manifest = inspect(
        checkpoint_path(args.checkpoint), args.data
    )
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "samples.npy", samples)
    quantiles.to_csv(args.output / "quantiles.csv", index=False)
    for name, values in [("first_step", first), ("manifest", manifest)]:
        (args.output / (name + ".json")).write_text(json.dumps(values, indent=2) + "\n")
    print(quantiles.round(3).to_string(index=False))
    print("One-step conditional Student-t parameters:", first)


if __name__ == "__main__":
    main()
