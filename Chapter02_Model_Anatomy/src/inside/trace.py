"""Record what each part of a network returns, count its parameters, and save a summary.

``Recorder`` registers PyTorch forward hooks on modules chosen by name. A hook runs every time its
module runs and receives the module's inputs and outputs; the recorder keeps a detached CPU copy of
the first tensor it finds. Nothing in the model changes: the hooks only read.

    with Recorder(model, {"patch embedding": "input_patch_embedding",
                          "encoder block 1": "encoder.block.0"}) as rec:
        model(...)
    show_table(tensor_table(rec.items()))
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd


def _first_tensor(obj):
    import torch

    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = _first_tensor(item)
            if found is not None:
                return found
    for name in ("last_hidden_state", "hidden_states", "prediction_outputs", "logits"):
        value = getattr(obj, name, None)
        if value is not None:
            return _first_tensor(value)
    return None


class Recorder:
    """Keep the output (or input) tensor of named modules during a forward pass.

    ``names`` maps a label to a module name as ``model.named_modules()`` lists it. With
    ``every_call=True`` the recorder keeps a list with one tensor per call (useful for modules that
    run once per decoding step); otherwise it keeps the last call only.
    """

    def __init__(self, model, names: dict[str, str], what: str = "output", every_call: bool = False):
        modules = dict(model.named_modules())
        missing = [n for n in names.values() if n not in modules]
        if missing:
            raise KeyError(f"no module named {missing}; see model.named_modules()")
        self.model, self.names, self.what, self.every_call = model, names, what, every_call
        self.records: "OrderedDict[str, object]" = OrderedDict()
        self._handles = []
        self._modules = {label: modules[name] for label, name in names.items()}

    def _hook(self, label):
        def hook(module, inputs, output):
            tensor = _first_tensor(inputs if self.what == "input" else output)
            if tensor is None:
                return
            tensor = tensor.detach().float().cpu().clone()
            if self.every_call:
                self.records.setdefault(label, []).append(tensor)
            else:
                self.records[label] = tensor
        return hook

    def __enter__(self):
        for label, module in self._modules.items():
            self._handles.append(module.register_forward_hook(self._hook(label)))
        return self

    def __exit__(self, *exc):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        return False

    def __getitem__(self, label):
        return self.records[label]

    def items(self):
        return self.records.items()


def describe(x) -> dict:
    """Shape and simple statistics of a tensor or array."""
    a = np.asarray(x.detach().float().cpu() if hasattr(x, "detach") else x, dtype=float)
    finite = a[np.isfinite(a)]
    return {"shape": " x ".join(str(s) for s in a.shape), "values": a.size,
            "mean": finite.mean() if finite.size else np.nan, "sd": finite.std() if finite.size else np.nan,
            "min": finite.min() if finite.size else np.nan, "max": finite.max() if finite.size else np.nan}


def tensor_table(rows: Iterable, note: dict | None = None) -> pd.DataFrame:
    """One row per stage: ``rows`` yields (stage, tensor) pairs; ``note`` adds a reading per stage."""
    out = []
    for stage, tensor in rows:
        if isinstance(tensor, list):
            tensor = tensor[-1]
        row = {"stage": stage, **describe(tensor)}
        if note is not None:
            row["what it holds"] = note.get(stage, "")
        out.append(row)
    return pd.DataFrame(out).set_index("stage")


def param_table(model, parts: dict[str, Iterable[str]]) -> pd.DataFrame:
    """Parameters by part of the network. ``parts`` maps a label to name prefixes; the rest is 'other'."""
    counts = OrderedDict((label, 0) for label in parts)
    other = 0
    for name, p in model.named_parameters():
        for label, prefixes in parts.items():
            if any(name.startswith(prefix) for prefix in prefixes):
                counts[label] += p.numel()
                break
        else:
            other += p.numel()
    if other:
        counts["other"] = other
    total = sum(counts.values())
    table = pd.DataFrame({"parameters": list(counts.values())}, index=list(counts.keys()))
    table["share"] = table["parameters"] / total
    table.loc["total"] = [total, 1.0]
    table["parameters"] = table["parameters"].astype(int)
    table.index.name = "part"
    return table


def time_call(fn: Callable, repeat: int = 3, warmup: int = 1) -> float:
    """Median wall-clock seconds of ``fn()`` after ``warmup`` untimed calls."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def show_table(df: pd.DataFrame, digits: int = 3, caption: str | None = None):
    """Display a table with readable numbers: integers with thousands separators, others rounded."""
    from IPython.display import display

    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "-"
            if float(v).is_integer() and abs(v) >= 1000:
                return f"{int(v):,}"
            return f"{v:.{digits}g}" if abs(v) < 1e-3 or abs(v) >= 1e5 else f"{v:,.{digits}f}"
        return v

    styled = df.map(fmt) if hasattr(df, "map") else df.applymap(fmt)
    if "share" in df.columns:
        styled["share"] = [f"{v:.1%}" for v in df["share"]]
    styler = styled.style
    if caption:
        styler = styler.set_caption(caption)
    display(styler)


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.DataFrame):
        return json.loads(value.to_json(orient="index"))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def save_summary(root: str | Path, key: str, summary: dict) -> Path:
    """Write ``results/inside/<key>.json``. Notebook 12 reads these files to compare the designs."""
    path = Path(root) / "results" / "inside" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(summary), indent=2, sort_keys=False) + "\n")
    return path
