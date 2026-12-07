# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Experiment tracking. Every run writes a JSON log (``results/runs/``); with ``tracking.mlflow: true`` in the
config (or ``CH04_MLFLOW=1``) and the ``mlflow`` package installed, the same record also goes to a local MLflow
store (``./mlruns``), where runs can be compared in the MLflow UI (``mlflow ui``)."""
from __future__ import annotations

import os


def mlflow_enabled(cfg: dict) -> bool:
    if not (cfg.get("tracking", {}).get("mlflow") or os.environ.get("CH04_MLFLOW") == "1"):
        return False
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    return True


def log_run(record: dict, cfg: dict) -> None:
    if not mlflow_enabled(cfg):
        return
    import mlflow

    mlflow.set_experiment(f"chapter4-{record['dataset']}")
    with mlflow.start_run(run_name=record["label"]):
        mlflow.log_params({"model": record["model"], "strategy": record["strategy"], "mode": record["mode"],
                           "device": record["device"], "trainable": record["parameters"]["trainable"]})
        tr = record.get("train", {})
        for row in tr.get("curve", []):
            if row.get("val_loss") is not None:
                mlflow.log_metric("val_loss", row["val_loss"], step=int(row["step"]))
            if row.get("train_loss") is not None:
                mlflow.log_metric("train_loss", row["train_loss"], step=int(row["step"]))
        mlflow.log_metrics({"best_step": tr.get("best_step", 0), "train_seconds": tr.get("seconds", 0.0)})
