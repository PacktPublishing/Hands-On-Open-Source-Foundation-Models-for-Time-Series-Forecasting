"""Chart style, tables and saved summaries shared by the Chapter 1 notebooks.

The colours and fonts match the notebooks of Chapters 2 to 4: DejaVu Sans (it ships with matplotlib, so a Mac,
Linux and Colab draw the same letters), quiet axes and one fixed order of series colours.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, GREEN, YELLOW, PINK, DARK_GREEN, VIOLET, RED = PALETTE
FAMILY_COLOURS = {"baseline": INK_2, "statistical": BLUE, "machine learning": GREEN, "deep learning": ORANGE,
                  "foundation model": VIOLET}


def set_style():
    """Quiet axes, light grid, thin lines: the chart style used in every notebook of the book."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.axisbelow": True,
        "axes.spines.right": False, "lines.linewidth": 1.4, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": True,
        "legend.facecolor": SURFACE, "legend.edgecolor": "none", "legend.framealpha": 0.85,
        "axes.prop_cycle": mpl.cycler(color=PALETTE), "figure.dpi": 110,
        "font.family": ["DejaVu Sans"], "font.sans-serif": ["DejaVu Sans"],
    })


def model_colours(names):
    """One fixed colour per model, in the order given (a model keeps its colour when others are filtered out)."""
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}


def _fmt(v, digits):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "–"
        if float(v).is_integer() and abs(v) >= 1000:
            return f"{int(v):,}"
        return f"{v:.{digits}g}" if (abs(v) < 1e-3 and v != 0) or abs(v) >= 1e5 else f"{v:,.{digits}f}"
    return v


def show_table(df: pd.DataFrame, digits: int = 3, caption: str | None = None, lower_better=(), higher_better=(),
               closest_to: dict | None = None, by_row: bool = False):
    """Display a table with readable numbers. The best value of each listed column (each row with ``by_row``) is in
    bold; ``closest_to`` maps a column to its target value (for example coverage_80: 0.8). Missing values show as a
    dash; the text above each table says why a value is missing."""
    from IPython.display import display

    shown = df.copy()
    bold = pd.DataFrame(False, index=df.index, columns=df.columns)
    targets = {**{c: "min" for c in lower_better}, **{c: "max" for c in higher_better}, **(closest_to or {})}
    if by_row:
        for idx in df.index:
            row = pd.to_numeric(df.loc[idx], errors="coerce")
            if row.notna().any():
                best = row.min() if targets.get(idx, "min") == "min" else row.max()
                bold.loc[idx] = row == best
    else:
        for col, how in targets.items():
            if col not in df.columns:
                continue
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().sum() == 0:
                continue
            if how == "min":
                best = values == values.min()
            elif how == "max":
                best = values == values.max()
            else:
                gap = (values - float(how)).abs()
                best = gap == gap.min()
            bold[col] = best.fillna(False)
    shown = shown.astype(object)
    for col in df.columns:
        shown[col] = [_fmt(v, digits) for v in df[col]]
    styler = shown.style.apply(lambda _: np.where(bold, "font-weight: bold", ""), axis=None)
    if caption:
        styler = styler.set_caption(caption)
    display(styler)


def save_summary(root, key: str, summary: dict) -> Path:
    """Write ``results/<key>.json``; the README and the tests read these numbers."""
    def plain(value):
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            return round(float(value), 6) if np.isfinite(value) else None   # JSON has no NaN: a missing value is null
        if isinstance(value, np.ndarray):
            return [plain(v) for v in value.tolist()]
        if isinstance(value, pd.DataFrame):
            return {str(k): plain(v) for k, v in value.to_dict(orient="index").items()}
        if isinstance(value, pd.Series):
            return {str(k): plain(v) for k, v in value.to_dict().items()}
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value

    path = Path(root) / "results" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(summary), indent=2) + "\n")
    return path


def plot_fan(ax, history: pd.Series, actual: pd.Series, median, lo=None, hi=None, *, colour=BLUE, label="forecast",
             lo95=None, hi95=None, show_history: int = 168):
    """History (grey), the held-out actual values (black), a forecast's median and its 80% (and 95%) interval."""
    past = history.iloc[-show_history:]
    ax.plot(past.index, past.to_numpy(), color=INK_2, lw=0.9, label="history")
    ax.plot(actual.index, actual.to_numpy(), color=INK, lw=1.2, label="actual (held out)")
    if lo95 is not None:
        ax.fill_between(actual.index, lo95, hi95, color=colour, alpha=0.12, lw=0, label="95% interval")
    if lo is not None:
        ax.fill_between(actual.index, lo, hi, color=colour, alpha=0.25, lw=0, label="80% interval")
    ax.plot(actual.index, median, color=colour, lw=1.4, label=label)
    ax.axvline(actual.index[0], color="#999999", lw=0.8, ls="--")
    return ax


def forecast_table(actual: pd.Series, forecasts: dict, every: int = 12, digits: int = 2) -> pd.DataFrame:
    """Actual values against every model's point forecast at every ``every``-th step, with the MAE and RMSE of each
    model over the whole horizon in the last two rows."""
    rows = list(range(every - 1, len(actual), every))
    table = pd.DataFrame({"step": [r + 1 for r in rows], "time": [actual.index[r] for r in rows],
                          "actual": actual.to_numpy()[rows]})
    for name, point in forecasts.items():
        table[name] = np.asarray(point)[rows]
    table = table.set_index(["step", "time"])
    errors = {}
    for name, point in forecasts.items():
        e = actual.to_numpy() - np.asarray(point)
        errors[name] = (float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2))))
    extra = pd.DataFrame({name: list(v) for name, v in errors.items()},
                         index=pd.MultiIndex.from_tuples([("MAE", "all steps"), ("RMSE", "all steps")]))
    return pd.concat([table, extra]).round(digits)


def save_forecasts(root, key: str, forecasts: dict, frames: dict, horizon: int) -> Path:
    """Write ``results/<key>_forecasts.csv``: one row per data set, model, origin and step, with the actual value,
    the point forecast and the nine quantiles 0.1 to 0.9 (empty where a model has none). Notebook 05 reads these.

    ``forecasts`` maps (model, data, origin) to a dict with ``point`` and ``quantiles`` (9 x horizon).
    """
    rows = []
    for (model, data, origin), r in forecasts.items():
        frame = frames[data]
        actual = frame["OT"].to_numpy()[origin:origin + horizon]
        dates = frame["date"].iloc[origin:origin + horizon].dt.strftime("%Y-%m-%d %H:%M").to_numpy()
        part = pd.DataFrame({"data": data, "model": model, "origin": origin, "step": np.arange(1, horizon + 1),
                             "date": dates, "actual": actual, "point": np.asarray(r["point"], float)})
        q = np.asarray(r["quantiles"], float)
        for i, tau in enumerate(np.round(np.arange(0.1, 1.0, 0.1), 1)):
            part[f"q{tau:.1f}"] = q[i]
        rows.append(part)
    path = Path(root) / "results" / f"{key}_forecasts.csv"
    pd.concat(rows, ignore_index=True).round(5).to_csv(path, index=False)
    return path
