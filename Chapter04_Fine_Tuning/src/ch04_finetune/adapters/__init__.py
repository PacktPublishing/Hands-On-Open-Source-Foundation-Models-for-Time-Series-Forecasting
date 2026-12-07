# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series
# Forecasting" (Packt). Licensed under the MIT License.
"""Fine-tuning adapters: ``get_adapter("chronos-bolt")``. Imports are lazy, as in Chapter 3's registry."""
from __future__ import annotations

import importlib

# key: (module, class, environment, notebook)
REGISTRY = {
    "chronos-bolt": ("chronos_bolt", "ChronosBoltFT", "ft-core", "01, 02"),
    "chronos2": ("chronos2", "Chronos2FT", "ft-core", "02"),
    "timesfm25": ("timesfm25", "TimesFM25FT", "ft-core", "03"),
    "ttm": ("ttm", "TTMFT", "ft-core", "04"),
    "moment": ("moment", "MomentFT", "moment", "05"),
    "moirai11": ("moirai", "MoiraiFT", "ft-moirai", "06"),
    "toto1": ("toto1", "Toto1FT", "ft-toto1", "07"),
    "lag-llama": ("lagllama", "LagLlamaFT", "ft-lagllama", "08"),
    "ttm_exog": ("ttm_exog", "TTMExogFT", "ft-core", "11b"),
    "moirai11_cov": ("moirai_cov", "MoiraiCovFT", "ft-moirai", "11c"),
}


def get_adapter(key: str, device: str | None = None, **kwargs):
    mod, cls, *_ = REGISTRY[key]
    module = importlib.import_module(f"{__name__}.{mod}")
    return getattr(module, cls)(device=device, **kwargs)
