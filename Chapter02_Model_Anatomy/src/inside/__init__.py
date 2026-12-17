"""Shared helpers for the Chapter 2 architecture notebooks (00 and 02 to 12).

Every notebook follows the same ETTh1 window through a model, stage by stage:

* ``data``: the window (512 hours of oil temperature before midnight on 24 October 2017,
  the six load columns, calendar features) and the 96 hours that follow it.
* ``trace``: forward hooks that record the tensor each part of a network returns, tables of
  shapes and parameter counts, timing, and the summary file each notebook saves.
* ``plots``: the book's chart style and the figures the notebooks share (window, patches,
  attention maps, token maps, forecast fans).
"""
from .data import CONTEXT, HORIZON, LOADS, ORIGIN, Window, get_window, load_ett  # noqa: F401
from .plots import (PALETTE, plot_attention, plot_fan, plot_patches, plot_tokens, plot_window,  # noqa: F401
                    set_style)
from .trace import (Recorder, describe, param_table, save_summary, show_table, tensor_table,  # noqa: F401
                    time_call)
