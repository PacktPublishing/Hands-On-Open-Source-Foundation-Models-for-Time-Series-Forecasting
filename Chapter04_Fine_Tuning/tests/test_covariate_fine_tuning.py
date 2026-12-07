"""Notebooks 11b and 11c: the exogenous TTM starts at the pretrained forecast, never reads a future it may not
know, and the 'added' strategy trains only the new layers. A small randomly initialised TinyTimeMixer stands in
for the checkpoint, so nothing is downloaded."""
import numpy as np
import pytest
import torch
from conftest import ROOTS  # noqa: F401  (puts both chapters' code on the path)

from ch04_finetune.strategies import FamilySpec, apply_strategy

tsfm = pytest.importorskip("tsfm_public")


def tiny_ttm(channels=1, exog=(), seed=0, **kw):
    from tsfm_public.models.tinytimemixer import TinyTimeMixerConfig, TinyTimeMixerForPrediction

    torch.manual_seed(seed)
    cfg = TinyTimeMixerConfig(context_length=64, patch_length=8, patch_stride=8, prediction_length=16,
                              num_input_channels=channels, d_model=16, decoder_d_model=8, num_layers=2,
                              decoder_num_layers=2, **kw)
    if channels > 1:
        cfg.decoder_mode = "mix_channel"
        cfg.prediction_channel_indices = [0]
    if exog:
        cfg.exogenous_channel_indices = list(exog)
        cfg.enable_forecast_channel_mixing = True
    return TinyTimeMixerForPrediction(cfg).eval()


def exog_pair(seed=0):
    """A one-channel network and a three-channel exogenous network (channel 1 known-future, channel 2 past-only)
    that share every weight the one-channel network has; returns them and the names of the new weights."""
    plain = tiny_ttm(seed=seed)
    exog = tiny_ttm(channels=3, exog=(1,), seed=seed + 1)
    state = plain.state_dict()
    new = [n for n, _ in exog.named_parameters() if n not in state]
    exog.load_state_dict({**exog.state_dict(), **state})
    return plain, exog, new


def forecast(net, X, F=None):
    kw = {} if F is None else {"future_values": torch.tensor(F)}
    with torch.no_grad():
        return net(past_values=torch.tensor(X), return_loss=False, **kw).prediction_outputs[..., 0].numpy()


def test_zero_initialised_new_layers_reproduce_the_pretrained_forecast():
    from ch04_finetune.adapters.ttm_exog import zero_new_layers

    plain, exog, new = exog_pair()
    assert any("channel_feature_mixer" in n for n in new) and any(n.startswith("head.fcm_block") for n in new)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 64, 3)).astype(np.float32)
    F = rng.normal(size=(5, 16, 3)).astype(np.float32)
    assert np.abs(forecast(exog, X, F) - forecast(plain, X[..., :1])).max() > 1e-3     # random: not the same
    zeroed = zero_new_layers(exog, set(new))
    assert zeroed and all(n in new for n in zeroed)
    np.testing.assert_allclose(forecast(exog, X, F), forecast(plain, X[..., :1]), atol=1e-5)


def test_only_known_future_values_move_the_forecast():
    _, exog, _ = exog_pair(seed=3)                   # random new layers: every block is active
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 64, 3)).astype(np.float32)
    F = rng.normal(size=(4, 16, 3)).astype(np.float32)
    y0 = forecast(exog, X, F)
    for channel, may_move in ((0, False), (1, True), (2, False)):   # target, known-future, past-only
        F2 = F.copy()
        F2[..., channel] += 5.0
        moved = np.abs(forecast(exog, X, F2) - y0).max()
        assert (moved > 1e-4) == may_move, (channel, moved)


def test_added_strategy_trains_only_the_new_layers():
    _, exog, new = exog_pair()
    prefixes = tuple(sorted({n.split(".channel_feature_mixer")[0] + ".channel_feature_mixer"
                             if "channel_feature_mixer" in n else "head.fcm_block" for n in new}))
    fam = FamilySpec(head=("head",), blocks=("backbone",), lora_targets=(), extra_trainable_with_head=("decoder",),
                     added=prefixes)
    net, rep = apply_strategy(exog, {"kind": "added"}, fam)
    assert {n for n, p in net.named_parameters() if p.requires_grad} == set(new)
    assert rep["trainable"] == sum(p.numel() for n, p in net.named_parameters() if n in new)


def test_future_block_repeats_the_last_known_value():
    from ch04_finetune.adapters.ttm_exog import _pad_future

    F = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    out = _pad_future(F, 5)
    assert out.shape == (1, 2, 5) and (out[..., 3:] == F[..., -1:]).all()
    assert _pad_future(F, 2).shape == (1, 2, 2)


def test_moirai_covariate_channels_follow_the_plan():
    from ch04_finetune.adapters.moirai_cov import MoiraiCovFT

    ad = MoiraiCovFT.__new__(MoiraiCovFT)              # no checkpoint: only the channel bookkeeping
    plan = {"targets": ["copper", "zinc"], "joint": True, "known_future": [], "past_only": ["usd", "real_rate_10y"]}
    ad.prepare(plan)
    assert (ad.n_target, ad.n_known, ad.n_past) == (2, 0, 2)
    assert ad._columns(plan) == [["copper", "zinc", "usd", "real_rate_10y"]]
    with pytest.raises(ValueError):
        ad.prepare({**plan, "joint": False})
