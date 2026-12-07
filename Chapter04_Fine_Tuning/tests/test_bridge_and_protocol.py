"""The bridge finds Chapter 3, and the fine-tuning protocol never reaches into a test window."""
import numpy as np
import pandas as pd
import pytest
from conftest import ROOTS

from ch04_finetune.bridge import load_config, verify_chapter3
from ch04_finetune.protocol import assert_no_leakage, make_protocol, timeline

DATASETS = ["D1", "D2", "D3", "D4", "B1", "B2"]
CFG = load_config(ROOTS.ch4)


def _data(name):
    from ch03_zeroshot.data import load_frame, load_manifest

    return load_frame(ROOTS.ch3, name), load_manifest(ROOTS.ch3, name)


def test_chapter3_snapshot_is_the_books():
    assert verify_chapter3(ROOTS.ch3, CFG) == []


@pytest.mark.parametrize("name", DATASETS)
def test_protocol_blocks_are_in_time_order(name):
    frame, manifest = _data(name)
    p = make_protocol(frame, manifest, CFG)
    assert_no_leakage(p, frame, manifest)
    first_test = manifest["test_start"].min()
    assert frame.index[p.cut] == first_test
    assert frame.index[p.train_hi - 1] < frame.index[p.val_start] <= frame.index[p.cut - 1] < first_test
    # the validation windows are exactly Chapter 3's validation_rows
    from ch03_zeroshot.data import validation_rows

    g = "monthly" if name in ("D3", "D4") else "daily"
    v = CFG["protocol"]["validation"][g]
    ref = validation_rows(frame, manifest, v["horizon"], windows=v["windows"])
    pd.testing.assert_frame_equal(p.val_rows.reset_index(drop=True), ref.reset_index(drop=True))


@pytest.mark.parametrize("name", DATASETS)
def test_training_cap_and_budget_override(name):
    frame, manifest = _data(name)
    p = make_protocol(frame, manifest, CFG)
    g = "monthly" if name in ("D3", "D4") else "daily"
    cap = CFG["protocol"]["max_train_rows"][g]
    if cap is not None:
        assert p.n_train <= cap
    small = make_protocol(frame, manifest, CFG, max_train_rows=100)
    assert small.n_train == 100 and small.train_hi == p.train_hi


def test_cut_dates_match_the_plan():
    expected = {"D1": "2025-07-08", "D3": "2023-08-01", "B1": "2024-12-10", "B2": "2024-12-12"}
    for name, day in expected.items():
        frame, manifest = _data(name)
        assert str(make_protocol(frame, manifest, CFG).cut_date.date()) == day


def test_timeline_has_every_test_window():
    frame, manifest = _data("D3")
    t = timeline(frame, manifest, make_protocol(frame, manifest, CFG))
    assert (t["block"] == "test").sum() == len(manifest)
    assert t.loc[t["block"] == "validation", "end"].iloc[0] < t.loc[t["block"] == "test", "start"].min()
