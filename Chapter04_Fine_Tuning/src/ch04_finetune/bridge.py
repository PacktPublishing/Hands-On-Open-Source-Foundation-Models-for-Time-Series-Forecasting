# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Connect Chapter 4 to Chapter 3.

Chapter 4 builds no dataset of its own. It reads Chapter 3's frozen snapshot (``input_timeseries/``), its split
manifest (``data/splits/``), its stored forecasts (``results/forecasts/``) and imports its shared code
(``src/ch03_dataprep``, ``src/ch03_zeroshot``). This module finds the Chapter 3 folder, checks that its data are
the ones the book's numbers come from, and puts its ``src/`` on ``sys.path``.

Where it looks, in order:
1. the folder named by the environment variable ``CH03_ROOT``;
2. ``Chapter03_Zero_Shot_Forecasting`` next to the Chapter 4 folder (the book repository's layout);
3. ``Packt_GitHub_Repo/Chapter03_Zero_Shot_Forecasting`` in any parent folder (a working copy kept beside it).
"""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

CH03_NAME = "Chapter03_Zero_Shot_Forecasting"
CONFIG = Path("configs") / "finetune.yaml"


@dataclass(frozen=True)
class Roots:
    ch3: Path   # the Chapter 3 folder (data, splits, stored results, shared code)
    ch4: Path   # this chapter's folder (results of fine-tuning)


def chapter4_root(start=None) -> Path:
    """The Chapter 4 folder: the one holding ``src/ch04_finetune`` and ``configs/``."""
    here = Path(start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "src" / "ch04_finetune").is_dir() and (p / "configs").is_dir():
            return p
    raise FileNotFoundError("Run the notebook from inside the Chapter 4 folder (Chapter04_Fine_Tuning).")


def _is_chapter3(p: Path) -> bool:
    return ((p / "src" / "ch03_zeroshot").is_dir() and (p / "input_timeseries").is_dir()
            and (p / "data" / "splits" / "split_manifest.csv").is_file())


def find_chapter3(ch4: Path | None = None) -> Path:
    """Locate the Chapter 3 folder (see the module docstring for the search order)."""
    env = os.environ.get("CH03_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if _is_chapter3(p):
            return p
        raise FileNotFoundError(f"CH03_ROOT={env} is not a Chapter 3 folder (no src/ch03_zeroshot, "
                                "input_timeseries/ or data/splits/split_manifest.csv).")
    ch4 = Path(ch4 or chapter4_root()).resolve()
    for parent in ch4.parents:
        for cand in (parent / CH03_NAME, parent / "Packt_GitHub_Repo" / CH03_NAME):
            if _is_chapter3(cand):
                return cand.resolve()
    raise FileNotFoundError(
        f"Chapter 3 was not found next to {ch4}. Clone the whole book repository (both chapter folders sit side by "
        f"side), or set CH03_ROOT to the path of {CH03_NAME}.")


def load_config(ch4: Path | None = None) -> dict:
    """The chapter's single configuration file, ``configs/finetune.yaml``."""
    ch4 = Path(ch4 or chapter4_root())
    return yaml.safe_load((ch4 / CONFIG).read_text())


def sha16(path: Path) -> str:
    """First 16 hex digits of a file's SHA-256 (enough to tell two snapshots apart)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def verify_chapter3(ch3: Path, cfg: dict) -> list[str]:
    """Files of Chapter 3 whose checksum differs from the one the book's results were computed on."""
    bad = []
    for rel, expected in cfg["chapter3_fingerprint"].items():
        p = ch3 / rel
        if not p.is_file():
            bad.append(f"{rel}: missing")
        elif sha16(p) != expected:
            bad.append(f"{rel}: changed (sha256 {sha16(p)}..., expected {expected}...)")
    return bad


def connect(start=None, strict: bool = True) -> Roots:
    """Find both chapters, check Chapter 3's data and make its code importable.

    strict=True stops with an error when Chapter 3's snapshot or split manifest differs from the book's; with
    strict=False it only warns (for readers who refreshed the data on purpose with Chapter 3's Notebook 00).
    """
    ch4 = chapter4_root(start)
    ch3 = find_chapter3(ch4)
    cfg = load_config(ch4)
    problems = verify_chapter3(ch3, cfg)
    if problems:
        msg = ("Chapter 3's data differ from the snapshot this chapter's stored results were computed on:\n  "
               + "\n  ".join(problems))
        if strict:
            raise RuntimeError(msg + "\nRestore Chapter 3's input_timeseries/ and data/splits/ from the repository, "
                               "or call connect(strict=False) to continue with your own data.")
        import warnings

        warnings.warn(msg, stacklevel=2)
    for src in (ch3 / "src", ch4 / "src"):
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
    return Roots(ch3=ch3, ch4=ch4)
