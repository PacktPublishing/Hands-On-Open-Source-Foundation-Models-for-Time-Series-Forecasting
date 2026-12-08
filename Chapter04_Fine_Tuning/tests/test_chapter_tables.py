"""The chapter's Tables 4.2 and 4.3 (scripts/make_chapter_tables.py) agree with the stored results."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from conftest import ROOTS  # noqa: F401  (puts both chapters' code on the path)

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("make_chapter_tables", ROOT / "scripts" / "make_chapter_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same(computed: pd.DataFrame, name: str):
    stored = pd.read_csv(ROOT / "results" / "tables" / name)
    computed = computed.round(3)
    assert list(computed.columns) == list(stored.columns)
    for col in computed.columns:
        a, b = computed[col], stored[col]
        if pd.api.types.is_numeric_dtype(b) and pd.api.types.is_numeric_dtype(a):
            assert np.allclose(a.to_numpy(float), b.to_numpy(float), atol=5e-4, equal_nan=True), col
        else:
            assert (a.fillna("").astype(str) == b.fillna("").astype(str)).all(), col


def test_chapter_tables_match_the_stored_csv_files():
    script = _script()
    mase = script.mean_mase()
    _same(script.models_datasets(mase), "table_ch04_chapter_models_datasets.csv")
    _same(script.bolt_strategies(mase), "table_ch04_chapter_strategies.csv")


def test_chapter_tables_hold_the_numbers_quoted_in_the_book():
    t42 = pd.read_csv(ROOT / "results" / "tables" / "table_ch04_chapter_models_datasets.csv").set_index("model")
    assert t42.loc["TTM-r2", "D1 deployed"] == 0.658 and t42.loc["TTM-r2", "D1 strategy"] == "head"
    assert t42.loc["Chronos-Bolt (small)", "D3 zero-shot"] == 2.562
    t43 = pd.read_csv(ROOT / "results" / "tables" / "table_ch04_chapter_strategies.csv").set_index("strategy")
    assert t43.loc["BitFit", "D1"] == 0.661 and t43.loc["BitFit", "trained weights"] == 22656
    assert t43.loc["DoRA", "trained weights"] - t43.loc["LoRA", "trained weights"] == 37440
