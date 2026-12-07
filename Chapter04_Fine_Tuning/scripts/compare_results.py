# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Compare your re-run of Chapter 4 with the results stored in the book's repository.

After re-running notebooks with FULL_RUN = True, run this from the chapter's folder (environment env-ft-core):

    python scripts/compare_results.py              # results/ against scripts/reference/
    python scripts/compare_results.py --tol 0.05   # flag relative differences above 5% (default 10%)

On Colab, add a cell at the end of any env-ft-core notebook (12 or 13, say) with
``%run scripts/compare_results.py``.

It summarises results/ three ways and compares each with the summary of the stored results in scripts/reference/:

1. runs: every run record in results/runs/ and results/runs_robust/ (validation score, step kept, steps run);
2. scores: every forecast in results/forecasts*/ (mean test MASE and WQL over all its series, horizons and windows);
3. deployed: for each dataset and model, the run the protocol deploys (the lowest validation score).

A run whose record has the stored finish time was not re-run, and its forecast file is checked byte for byte.
Re-runs on another machine do not match to the last digit: a GPU sums in another order than a CPU, and early
stopping can then keep another step. Differences are flagged only above the tolerance, or when the protocol
deploys another run. The three comparison tables go to results/tables/retrain_comparison_*.csv.

    python scripts/compare_results.py --write-reference   # maintainers: store results/ as the new reference
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ch04_finetune.bridge import connect  # noqa: E402

REFERENCE = ROOT / "scripts" / "reference"
SUBS = ("forecasts", "forecasts_cross", "forecasts_wise", "forecasts_context", "forecasts_own")


def run_summary(root4: Path) -> pd.DataFrame:
    """One row per run record: where it is, what it kept and its validation scores."""
    rows = []
    for folder in ("runs", "runs_robust", "runs_own"):
        base = root4 / "results" / folder
        for f in sorted(base.glob("*/*.json")) if base.exists() else []:
            r = json.loads(f.read_text())
            t = r.get("train") or {}
            v = r.get("validation_wql") or {}
            rows.append({"folder": folder, "dataset": f.parent.name, "label": f.stem, "kept": r.get("kept"),
                         "best_step": t.get("best_step"), "steps_run": t.get("steps_run"),
                         "val_zero_shot": v.get("zero_shot"), "val_fine_tuned": v.get("fine_tuned"),
                         "device": r.get("device"), "finished_utc": r.get("finished_utc")})
    return pd.DataFrame(rows)


def score_summary(root3: Path, root4: Path) -> pd.DataFrame:
    """One row per forecast file: mean test MASE and WQL over all its rows, and the file's checksum."""
    from ch04_finetune.report import scores_cached

    parts = []
    for sub in SUBS:
        if not (root4 / "results" / sub).exists():
            continue
        sc = scores_cached(root3, root4, sub=sub)       # scores only files that are new or changed
        if sc.empty:
            continue
        table = "" if sub == "forecasts" else "_" + sub.replace("forecasts_", "")
        md5 = pd.read_csv(root4 / "results" / "tables" / f"scores_per_forecast{table}.csv",
                          usecols=["dataset", "model", "source_md5"]).drop_duplicates(["dataset", "model"])
        agg = (sc.groupby(["dataset", "model"]).agg(MASE=("MASE", "mean"), WQL=("WQL", "mean"), rows=("MASE", "size"))
               .reset_index().merge(md5, on=["dataset", "model"], how="left"))
        present = {(f.parent.name, f.stem) for f in (root4 / "results" / sub).glob("*/*.csv")}
        agg = agg[[k in present for k in zip(agg["dataset"], agg["model"])]]   # not rows of files since removed
        parts.append(agg.assign(folder=sub))
    cols = ["folder", "dataset", "model", "MASE", "WQL", "rows", "source_md5"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def deployed_summary(root4: Path) -> pd.DataFrame:
    """The run the protocol deploys for each dataset and model (stored runs/ only, as in Notebooks 12 and 13)."""
    from ch04_finetune.report import load_runs
    from ch04_finetune.study import deployed

    recs = load_runs(root4)
    keys = sorted({(d, lab.split("__")[0]) for d, lab in recs})
    return pd.DataFrame([{"dataset": d, "model": k, "deployed": deployed(recs, d, k)} for d, k in keys])


def rel_gap(new: pd.Series, ref: pd.Series) -> pd.Series:
    return (new - ref).abs() / ref.abs().where(ref.abs() > 0)


def compare(new: dict, ref: dict, tol: float) -> dict:
    runs = ref["runs"].merge(new["runs"], on=["folder", "dataset", "label"], how="outer", suffixes=("_stored", "_now"),
                             indicator=True)
    runs["re-run"] = runs["finished_utc_now"].notna() & (runs["finished_utc_now"] != runs["finished_utc_stored"])
    runs["val_gap"] = rel_gap(runs["val_fine_tuned_now"], runs["val_fine_tuned_stored"])
    runs["kept_same"] = runs["kept_stored"] == runs["kept_now"]
    runs["status"] = np.select(
        [runs["_merge"] == "left_only", runs["_merge"] == "right_only", ~runs["re-run"],
         runs["val_gap"].fillna(0) > tol, ~runs["kept_same"]],
        ["missing now", "new run (not in the book)", "stored (not re-run)", f"validation score differs by > {tol:.0%}",
         "kept other weights"], default="close")
    scores = ref["scores"].merge(new["scores"], on=["folder", "dataset", "model"], how="outer",
                                 suffixes=("_stored", "_now"), indicator=True)
    scores["identical"] = scores["source_md5_stored"] == scores["source_md5_now"]
    scores["MASE_gap"] = rel_gap(scores["MASE_now"], scores["MASE_stored"])
    scores["WQL_gap"] = rel_gap(scores["WQL_now"], scores["WQL_stored"])
    scores["status"] = np.select(
        [scores["_merge"] == "left_only", scores["_merge"] == "right_only", scores["identical"],
         (scores["MASE_gap"].fillna(0) > tol) | (scores["WQL_gap"].fillna(0) > tol)],
        ["missing now", "new forecast (not in the book)", "identical", f"test score differs by > {tol:.0%}"],
        default="close")
    dep = ref["deployed"].merge(new["deployed"], on=["dataset", "model"], how="outer", suffixes=("_stored", "_now"))
    dep["status"] = np.where(dep["deployed_stored"].fillna("-") == dep["deployed_now"].fillna("-"), "same",
                             "another run deployed")
    for t in (runs, scores):
        t.drop(columns="_merge", inplace=True)
    return {"runs": runs, "scores": scores, "deployed": dep}


def report(cmp: dict, tol: float) -> None:
    runs, scores, dep = cmp["runs"], cmp["scores"], cmp["deployed"]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_rows", 200)
    print(f"Run records: {len(runs)}; re-run since the stored results: {int(runs['re-run'].sum())}")
    print(runs["status"].value_counts().to_string(), "\n")
    print(f"Forecast files: {len(scores)}")
    print(scores["status"].value_counts().to_string(), "\n")
    print(f"Deployed runs (dataset x model): {len(dep)}, the same run: {int((dep['status'] == 'same').sum())}\n")
    rerun = runs[runs["re-run"]]
    if len(rerun):
        print("Re-run records, validation score (WQL on the validation windows) and step kept, stored vs now:")
        print(rerun[["dataset", "label", "val_fine_tuned_stored", "val_fine_tuned_now", "val_gap", "best_step_stored",
                     "best_step_now", "kept_now", "device_now", "status"]].round(4).to_string(index=False), "\n")
    off = scores[scores["status"].str.startswith(("test", "missing"))]
    if len(off):
        print(f"Forecasts whose mean test MASE or WQL differs by more than {tol:.0%} (or that are missing):")
        print(off[["folder", "dataset", "model", "MASE_stored", "MASE_now", "MASE_gap", "WQL_stored", "WQL_now",
                   "WQL_gap", "status"]].round(4).to_string(index=False), "\n")
    moved = dep[dep["status"] != "same"]
    if len(moved):
        print("Datasets and models where the protocol now deploys another run:")
        print(moved.to_string(index=False), "\n")
    close = (~runs["status"].isin([f"validation score differs by > {tol:.0%}", "kept other weights", "missing now"])
             ).all() and len(off) == 0 and len(moved) == 0
    if not runs["re-run"].any() and (scores["status"] == "identical").all():
        verdict = "nothing has been re-run yet: every run record and forecast is the stored one."
    elif close:
        verdict = (f"every re-run is within {tol:.0%} of the stored result and the protocol deploys the same runs. "
                   "Records marked 'stored (not re-run)' come from notebooks you have not re-run with FULL_RUN = True.")
    else:
        verdict = ("see the differences above. A few are expected on a GPU (early stopping can keep another step); "
                   "a missing run means its notebook has not been re-run with FULL_RUN = True.")
    print("Verdict:", verdict)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tol", type=float, default=0.10, help="relative difference to flag (default 0.10)")
    ap.add_argument("--write-reference", action="store_true",
                    help="store the summary of results/ in scripts/reference/")
    args = ap.parse_args()
    roots = connect(ROOT)
    new = {"runs": run_summary(ROOT), "scores": score_summary(Path(roots.ch3), ROOT),
           "deployed": deployed_summary(ROOT)}
    if args.write_reference:
        REFERENCE.mkdir(parents=True, exist_ok=True)
        for name, t in new.items():
            t.to_csv(REFERENCE / f"{name}.csv", index=False)
        print(f"wrote {', '.join(f'{k} ({len(v)} rows)' for k, v in new.items())} to {REFERENCE}")
        return
    ref = {name: pd.read_csv(REFERENCE / f"{name}.csv") for name in new}
    cmp = compare(new, ref, args.tol)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, t in cmp.items():
        t.to_csv(out / f"retrain_comparison_{name}.csv", index=False)
    report(cmp, args.tol)
    print(f"\nTables: {out}/retrain_comparison_runs.csv, _scores.csv, _deployed.csv")


if __name__ == "__main__":
    main()
