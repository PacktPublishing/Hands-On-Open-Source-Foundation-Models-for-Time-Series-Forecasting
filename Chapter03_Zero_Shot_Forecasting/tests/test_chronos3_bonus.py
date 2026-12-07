"""The Chronos-3 bonus (bonus/chronos3/) stays outside the chapter, follows the chapter's run design, and its figures
state the released configuration.

* Chronos-3 is not in the chapter's model registry or capability table, so Notebooks 05a to 12 and their tables are
  unchanged, and everything it writes is under results/bonus_chronos3/;
* the adapter forecasts each item on its own (no cross-learning between rolling windows);
* every number its architecture figures state equals the checkpoint's config.json (snapshots in data/model_configs/);
* the stored forecasts cover every split of Notebook 04 and carry the true values of the data;
* both notebooks were saved after a clean run.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ch03_zeroshot import chronos3_bonus as c3
from ch03_zeroshot.architectures import ARCH
from ch03_zeroshot.capabilities import ZERO_SHOT_MODELS
from ch03_zeroshot.data import load_frame, load_manifest
from ch03_zeroshot.models import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "bonus" / "chronos3").glob("*.ipynb"))
DATASETS = ["D1", "D2", "D3", "D4", "B1", "B2"]


def lookup(cfg, path):
    for part in path.split("."):
        cfg = cfg[part]
    return cfg


def test_chapter_models_unchanged():
    assert not any(k.startswith("chronos3") for k in REGISTRY)
    assert not any(r[0].startswith("chronos3") for r in ZERO_SHOT_MODELS)
    assert c3.OUT == Path("results") / "bonus_chronos3"


@pytest.mark.parametrize("key", c3.KEYS)
def test_adapter_reads_every_input_and_keeps_items_apart(key):
    from ch03_zeroshot.models.chronos3 import REVISIONS, SETTINGS

    model = c3.get_model(key)
    assert (model.supports_multivariate, model.supports_past_covariates, model.supports_future_covariates) == \
        (True, True, True)
    assert SETTINGS["cross_learning"] is False
    assert model.checkpoint in REVISIONS


@pytest.mark.parametrize("key", c3.KEYS)
def test_figure_numbers_match_released_config(key):
    from ch03_zeroshot.models.chronos3 import REVISIONS

    snap = json.loads((ROOT / "data" / "model_configs" / f"{key}.json").read_text())
    model = c3.get_model(key)
    assert snap["checkpoint"] == model.checkpoint and snap["revision"] == REVISIONS[model.checkpoint]
    for path, value in ARCH[key]["config"].items():
        assert lookup(snap["config"], path) == value, f"{key}: {path}"
    assert len(snap["config"]["chronos_config"]["quantiles"]) == 103


@pytest.mark.parametrize("dataset", DATASETS)
def test_stored_forecasts_cover_every_split(dataset):
    man = load_manifest(ROOT, dataset)
    frame = load_frame(ROOT, dataset)
    fc = c3.load_forecasts(ROOT, c3.KEYS, [dataset])
    assert set(fc["model"]) == set(c3.KEYS)
    for key, g in fc.groupby("model"):
        have = set(map(tuple, g[["horizon", "window"]].drop_duplicates().to_numpy()))
        assert have == set(map(tuple, man[["horizon", "window"]].to_numpy())), key
        assert not g["y_pred"].isna().any(), key
        truth = frame.stack().rename("v").reset_index()
        truth.columns = ["ds", "series", "v"]
        m = g.merge(truth, on=["ds", "series"], how="left")
        assert np.allclose(m["y_true"], m["v"]), key


def test_cutoff_table_counts_windows():
    t = c3.cutoff_table(ROOT, DATASETS)
    assert t.loc["D1", "start on or before 15 Jan 2025"] == 0
    assert t.loc["D3", "start on or before 15 Jan 2025"] == 4
    assert t.loc["B1", "start on or before 15 Jan 2025"] == 1


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_saved_with_outputs_and_no_errors(path):
    nb = json.loads(path.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c.get("execution_count") for c in code), f"{path.name} has cells that were not run"
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, f"{path.name} was saved with an error output"


def test_two_notebooks():
    assert [p.name[:2] for p in NOTEBOOKS] == ["01", "02"]


def test_chapter_score_cache_untouched_by_bonus():
    s = pd.read_csv(ROOT / "results" / "tables" / "scores_per_forecast.csv", usecols=["model"])
    assert not s["model"].str.startswith("chronos3").any()
