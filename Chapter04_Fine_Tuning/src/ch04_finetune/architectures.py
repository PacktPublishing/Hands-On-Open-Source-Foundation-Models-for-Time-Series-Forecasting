# Copyright (c) 2026 Shovon Sengupta and Tanujit Chakraborty.
# Companion code for "Hands-On Open-Source Foundation Models for Time Series Forecasting" (Packt).
# Licensed under the MIT License.
"""Architecture figures of the models Chapter 3 did not draw (MOMENT), in Chapter 3's drawing style.

Uses ``ch03_zeroshot.diagrams`` (the same boxes, blocks and notes as Chapter 3's figures). Facts checked against
``AutonLab/MOMENT-1-small`` (config.json: flan-t5-small encoder, 8 layers, d_model 512, 6 heads, gated-GELU
feed-forward of 1,024; seq_len 512, patch_len 8), ``momentfm`` 0.1.4 (``PatchEmbedding``: linear 8 -> 512 without
bias, a learned mask vector, sinusoidal positions; ``ForecastingHead``: flatten, linear to the horizon, then
dropout) and the MOMENT paper, Section 3 (30% of the patches masked; weights randomly initialised).
"""
from __future__ import annotations


def moment_spec():
    from ch03_zeroshot.diagrams import Block, Box, Column, Note, Res, Spec

    # Row 1 is the pretrained encoder, row 2 the forecasting head. Row 2's input is written as text (a label in
    # brackets), so the drawing does not show the patch embeddings as a time series.
    return Spec("moment", "MOMENT-1 small (Auton Lab): a masked-patch encoder and a forecasting head", [
        Column(title="Pretrained encoder (frozen in a linear probe)", inp="one univariate context of exactly 512 steps",
               out="", items=[
                   Box("RevIN: standardise by the context's mean and sd", name="revin"),
                   Box("64 patches of 8 steps (+ observed mask)"),
                   Box("Linear patch embedding (8 → 512) + sinusoidal position", name="emb"),
                   Block([Res([Box("RMSNorm"), Box("Self-attention, 6 heads\n(T5 relative position bias)", "dark")]),
                          Res([Box("RMSNorm"), Box("Feed forward (gated GELU, 1024)", "mid")])],
                         repeat="8", name="enc"),
                   Box("Final RMSNorm: 64 patch vectors of 512", name="enc_out")]),
        Column(title="Forecasting head (new, trained on our data)", inp="(the 64 × 512 patch vectors from row 1)",
               out="H future values",
               items=[Box("Flatten (64 × 512 = 32,768)"),
                      Box("Linear 32,768 → H", "accent", name="head"),
                      Box("Dropout 10% (training only)"),
                      Box("Undo RevIN (back to the series' scale)")])],
        notes=[Note("emb", "Pretraining hid 30% of the patches behind a learned [MASK] vector and trained the "
                           "encoder to rebuild them", "left"),
               Note("enc", "T5 layout (the Flan-T5-small encoder configuration), trained from random weights on "
                           "time series; T5's word-embedding table (16.4M weights) is in the checkpoint but never used",
                    "right"),
               Note("head", "One head per horizon: 32,768 × H + H weights (229k for 7 days, 2.9M for 90)", "right")])


def figure(key="moment", path=None, show=True):
    from ch03_zeroshot.diagrams import draw_h

    if key != "moment":
        raise KeyError(key)
    return draw_h(moment_spec(), path=path, show=show)
