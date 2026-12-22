"""Every notebook's setup cell finds the chapter from the chapter folder or a directory inside it."""
import json
from pathlib import Path
import sys

import pytest
from IPython.core.inputtransformer2 import TransformerManager

CHAPTER = "Chapter01_Forecasting_Landscape"
NOTEBOOKS = sorted(Path(__file__).resolve().parents[1].glob("[0-9][0-9]_*.ipynb"))


def setup_cell(notebook):
    """The first code cell, with IPython's shell lines (!) turned into plain Python."""
    cell = next(c for c in json.loads(notebook.read_text())["cells"] if c["cell_type"] == "code")
    return TransformerManager().transform_cell("".join(cell["source"]))


def test_every_notebook_is_found():
    assert [p.name[:2] for p in NOTEBOOKS][:2] == ["00", "01"]


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name[:2])
@pytest.mark.parametrize("working_directory", ["chapter", "nested"])
def test_setup_finds_relocated_chapter(tmp_path, monkeypatch, notebook, working_directory):
    checkout = tmp_path / "an-arbitrarily-named-checkout"
    chapter = checkout / CHAPTER
    (chapter / "src/ch01_forecasting").mkdir(parents=True)
    (chapter / "src/ch01_forecasting/scores.py").write_text("")
    directory = {"chapter": chapter, "nested": chapter / "src/ch01_forecasting"}[working_directory]
    monkeypatch.chdir(directory)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    namespace = {}
    exec(compile(setup_cell(notebook), str(notebook), "exec"), namespace)
    assert namespace["ROOT"] == chapter.resolve()
    assert namespace["IN_COLAB"] is False
    assert str(chapter.resolve() / "src") in sys.path
