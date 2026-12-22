"""The five datasets of Chapter 1, loaded from the copies bundled in data/ and checked against their checksums.

ETTh1 and ETTh2 are the hourly records of two electricity transformers (ETDataset, CC BY-ND 4.0, files unchanged).
The three Monash sets are the Chronos team's Parquet copies of the Monash Time Series Forecasting Archive
(CC BY 4.0): M4 hourly, Hospital and Tourism monthly. Every loader returns a long table with the columns
``unique_id``, ``ds`` and ``y``, the layout that statsforecast, mlforecast and neuralforecast expect.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ETT_REVISION = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
MONASH_REVISION = "eeecad0b82a8c237e212ce6f8d1abecb513e2cec"
ETT_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
LOADS = ETT_COLUMNS[:-1]
# The book's protocol for ETTh1 and ETTh2: three 96-hour windows that start at the first test row
ORIGINS = (11520, 11616, 11712)
HORIZON = 96
TRAIN_END, VAL_END, TEST_END = 8640, 11520, 14400


@dataclass(frozen=True)
class Dataset:
    name: str            # the name used in the book and in the notebooks
    path: str            # relative to the chapter folder
    sha256: str
    url: str
    licence: str
    domain: str
    freq: str            # pandas frequency of the timestamps
    season: int          # the seasonal period used for the seasonal naive rule and the MASE scale
    horizon: int         # the standard forecast horizon of the dataset
    in_chronos_training: bool   # True if the Chronos and Chronos-Bolt training data contain the series
    what: str


DATASETS = {
    "ETTh1": Dataset(
        "ETTh1", "data/ETTh1.csv", "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
        f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{ETT_REVISION}/ETT-small/ETTh1.csv",
        "CC BY-ND 4.0", "energy", "h", 24, HORIZON, False,
        "oil temperature and six loads of transformer 1, hourly, Jul 2016 to Jun 2018"),
    "ETTh2": Dataset(
        "ETTh2", "data/ETTh2.csv", "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
        f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{ETT_REVISION}/ETT-small/ETTh2.csv",
        "CC BY-ND 4.0", "energy", "h", 24, HORIZON, False,
        "oil temperature and six loads of transformer 2, hourly, Jul 2016 to Jun 2018"),
    "M4 hourly": Dataset(
        "M4 hourly", "data/monash/m4_hourly.parquet",
        "ecf702e63a3ebfd5b0866cec8c2448fcc9fc5a52584480885a5142d34061d36f",
        f"https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/{MONASH_REVISION}/m4_hourly/"
        "train-00000-of-00001.parquet",
        "CC BY 4.0", "various", "h", 24, 48, True,
        "414 hourly series of the M4 competition (finance, industry, demographics and more)"),
    "Hospital": Dataset(
        "Hospital", "data/monash/monash_hospital.parquet",
        "ba3720171df9da41a20bc58bc270a7211561351a5ee14b49cefe2795d0509f4d",
        f"https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/{MONASH_REVISION}/monash_hospital/"
        "train-00000-of-00001.parquet",
        "CC BY 4.0", "healthcare", "MS", 12, 12, False,
        "767 monthly counts of patients by product group, Jan 2000 to Dec 2006"),
    "Tourism monthly": Dataset(
        "Tourism monthly", "data/monash/monash_tourism_monthly.parquet",
        "ac8d1c6a87cbdea71c1327828c58d9628f0be3dd322da545e17425b427c898ee",
        f"https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/{MONASH_REVISION}/"
        "monash_tourism_monthly/train-00000-of-00001.parquet",
        "CC BY 4.0", "tourism", "ME", 12, 24, False,
        "366 monthly tourism series of the Kaggle tourism forecasting competition"),
}
MONASH = ["M4 hourly", "Hospital", "Tourism monthly"]


def _checked(name: str, root: Path | None = None) -> Path:
    info = DATASETS[name]
    path = Path(root or ROOT) / info.path
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: it ships with the chapter folder ({info.url})")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != info.sha256:
        raise ValueError(f"{path.name} differs from the copy the notebooks were run with (sha256 {digest[:12]}...)")
    return path


def ett_frame(name: str = "ETTh1", root: Path | None = None) -> pd.DataFrame:
    """The whole ETT table: one row per hour, the date and the seven columns."""
    raw = pd.read_csv(_checked(name, root), parse_dates=["date"])
    if not raw["date"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f"{name} is not regularly hourly")
    if raw[ETT_COLUMNS].isna().any().any():
        raise ValueError(f"{name} has missing values")
    return raw


def load_ett(name: str = "ETTh1", columns=("OT",), root: Path | None = None) -> pd.DataFrame:
    """ETT columns in long format; ``unique_id`` is "<dataset>_<column>", for example "ETTh1_OT"."""
    raw = ett_frame(name, root)
    columns = ETT_COLUMNS if columns == "all" else list(columns)
    parts = [pd.DataFrame({"unique_id": f"{name}_{c}", "ds": raw["date"], "y": raw[c].astype(float)})
             for c in columns]
    return pd.concat(parts, ignore_index=True)


def ett_with_exog(name: str = "ETTh1", root: Path | None = None) -> pd.DataFrame:
    """The oil temperature as the target, the six loads as columns and two calendar columns known in advance."""
    raw = ett_frame(name, root)
    frame = pd.DataFrame({"unique_id": f"{name}_OT", "ds": raw["date"], "y": raw["OT"].astype(float)})
    for c in LOADS:
        frame[c] = raw[c].astype(float)
    frame["hour"] = raw["date"].dt.hour
    frame["dayofweek"] = raw["date"].dt.dayofweek
    return frame


def load_monash(name: str, root: Path | None = None):
    """One Monash dataset: (history, test, info). The test part is the last ``info.horizon`` values of every series,
    the split used by the Monash archive and the M4 competition; the history is everything before it."""
    info = DATASETS[name]
    raw = pd.read_parquet(_checked(name, root))
    hist, test = [], []
    for sid, stamps, values in zip(raw["id"], raw["timestamp"], raw["target"]):
        values = np.asarray(values, float)
        stamps = pd.to_datetime(np.asarray(stamps))
        if np.isnan(values).any():
            raise ValueError(f"{name}: series {sid} has missing values")
        frame = pd.DataFrame({"unique_id": str(sid), "ds": stamps, "y": values})
        hist.append(frame.iloc[:-info.horizon])
        test.append(frame.iloc[-info.horizon:])
    return pd.concat(hist, ignore_index=True), pd.concat(test, ignore_index=True), info


def dataset_table(root: Path | None = None) -> pd.DataFrame:
    """One row per dataset: what it is, its size and the protocol the notebooks use on it."""
    rows = []
    for name, info in DATASETS.items():
        if name.startswith("ETT"):
            frame = ett_frame(name, root)
            n_series, lengths = 7, [len(frame)] * 7
            span = f"{frame['date'].iloc[0]:%b %Y} to {frame['date'].iloc[-1]:%b %Y}"
        else:
            raw = pd.read_parquet(_checked(name, root))
            n_series, lengths = len(raw), raw["target"].apply(len).tolist()
            first = min(pd.to_datetime(t[0]) for t in raw["timestamp"])
            last = max(pd.to_datetime(t[-1]) for t in raw["timestamp"])
            # M4 ships start dates that are unreliable (some parse to 1917), so its span is not shown.
            span = "–" if name == "M4 hourly" else f"{first:%b %Y} to {last:%b %Y}"
        rows.append({"dataset": name, "domain": info.domain, "frequency": {"h": "hourly"}.get(info.freq, "monthly"),
                     "series": n_series, "shortest": min(lengths), "longest": max(lengths),
                     "values": int(sum(lengths)), "span": span, "season": info.season, "horizon": info.horizon,
                     "in Chronos training data": "yes" if info.in_chronos_training else "no",
                     "licence": info.licence})
    return pd.DataFrame(rows).set_index("dataset")
