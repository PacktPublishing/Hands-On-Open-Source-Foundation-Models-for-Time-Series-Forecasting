"""Window sampling, the strategy menu, WiSE-FT, L2-SP and the training loop on small models."""
import numpy as np
import torch
from conftest import ROOTS  # noqa: F401  (puts both chapters' code on the path)

from ch04_finetune.strategies import FamilySpec, apply_strategy, l2sp_penalty, merge_lora, snapshot, wise_ft
from ch04_finetune.trainer import TrainConfig, train
from ch04_finetune.windows import WindowSampler, Windows, left_pad, validation_windows


def test_sampler_stays_inside_its_rows_and_is_seeded():
    a = np.arange(1000, dtype=np.float32)[None]
    s1 = WindowSampler([a], context=64, target=16, min_past=32, seed=3)
    s2 = WindowSampler([a], context=64, target=16, min_past=32, seed=3)
    w1, w2 = s1.sample(50), s2.sample(50)
    np.testing.assert_array_equal(np.nan_to_num(w1.context), np.nan_to_num(w2.context))
    assert np.nanmax(w1.target) <= 999 and w1.target.shape == (50, 1, 16)
    # a target always follows its context directly
    last_ctx = w1.context[:, 0, -1]
    np.testing.assert_array_equal(w1.target[:, 0, 0], last_ctx + 1)
    # short contexts are left-padded with NaN, never with values from outside the array
    assert np.isnan(w1.context).any() or (w1.context[:, 0, 0] >= 0).all()


def test_left_pad_and_validation_windows():
    out = left_pad([np.ones((1, 3)), np.ones((1, 5))])
    assert out.shape == (2, 1, 5) and np.isnan(out[0, 0, :2]).all()
    import pandas as pd

    rows = pd.DataFrame({"n_context": [90, 95], "n_test": [5, 5]})
    w = validation_windows([np.arange(100.0)[None]], rows, context=10)
    assert w.context.shape == (2, 1, 10) and w.target[1, 0, -1] == 99


class Tiny(torch.nn.Module):
    """A two-block toy network with a head, for the strategy tests."""

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(2)])
        self.norm = torch.nn.LayerNorm(8)
        self.head = torch.nn.Linear(8, 4)

    def forward(self, x):
        for b in self.blocks:
            x = torch.relu(b(x))
        return self.head(self.norm(x))


FAM = FamilySpec(head=("head",), blocks=("blocks.0", "blocks.1"), lora_targets=("blocks.0", "blocks.1", "head"))


def trainable(m):
    return {n for n, p in m.named_parameters() if p.requires_grad}


def test_strategies_mark_the_right_parameters():
    m, rep = apply_strategy(Tiny(), {"kind": "head"}, FAM)
    assert trainable(m) == {"head.weight", "head.bias"} and rep["trainable"] == 36
    m, _ = apply_strategy(Tiny(), {"kind": "last_k", "k": 1}, FAM)
    assert trainable(m) == {"head.weight", "head.bias", "blocks.1.weight", "blocks.1.bias"}
    m, _ = apply_strategy(Tiny(), {"kind": "bitfit"}, FAM)
    assert all(n.endswith("bias") or n.startswith("norm") for n in trainable(m))
    m, _ = apply_strategy(Tiny(), {"kind": "none"}, FAM)
    assert trainable(m) == set()


def test_lora_starts_at_the_pretrained_model_and_merges():
    torch.manual_seed(0)
    base = Tiny()
    x = torch.randn(5, 8)
    y0 = base(x).detach()
    import copy

    m, rep = apply_strategy(copy.deepcopy(base), {"kind": "lora", "r": 2, "alpha": 4}, FAM)
    torch.testing.assert_close(m(x), y0)          # B = 0 at the start: identical forecasts
    assert rep["trainable"] == 2 * 2 * (8 + 8) + 2 * (8 + 4)
    merged = merge_lora(m)
    assert isinstance(merged, Tiny)


def test_wise_ft_endpoints_and_l2sp():
    a, b = Tiny(), Tiny()
    sa, sb = snapshot(a), snapshot(b)
    for k in sa:
        torch.testing.assert_close(wise_ft(sa, sb, 0.0)[k], sa[k])
        torch.testing.assert_close(wise_ft(sa, sb, 1.0)[k], sb[k])
    anchor = {n: p.detach().clone() for n, p in a.named_parameters()}
    assert float(l2sp_penalty(a, anchor, 0.1).detach()) == 0.0


class ToyAdapter:
    device = "cpu"

    def loss(self, net, w):
        x = torch.as_tensor(w.context[:, 0, -8:])
        y = torch.as_tensor(w.target[:, 0, :4])
        return torch.nn.functional.mse_loss(net(x), y)


def test_trainer_learns_restores_the_best_state_and_is_seeded():
    t = np.arange(3000, dtype=np.float32)
    series = (np.sin(t / 5.0))[None]
    sampler = lambda: WindowSampler([series], context=8, target=4, min_past=8, seed=0)  # noqa: E731
    val = sampler().sample(64)
    cfg = TrainConfig(steps=60, batch_size=32, lr=1e-2, eval_every=10, patience=10)
    torch.manual_seed(1)
    net = Tiny()
    res = train(ToyAdapter(), net, sampler(), val, cfg, log=None)
    assert res.best_val_loss < res.val_loss_zero_shot and res.best_step > 0
    torch.manual_seed(1)
    net2 = Tiny()
    res2 = train(ToyAdapter(), net2, sampler(), val, cfg, log=None)
    assert res2.best_val_loss == res.best_val_loss
    # learning rate zero: no step can improve, so the starting weights come back
    torch.manual_seed(1)
    net3 = Tiny()
    before = snapshot(net3)
    res3 = train(ToyAdapter(), net3, sampler(), val, TrainConfig(steps=20, batch_size=8, lr=0.0, eval_every=5), log=None)
    assert res3.best_step == 0
    for k, v in snapshot(net3).items():
        torch.testing.assert_close(v, before[k])


def test_without_the_fallback_the_best_trained_step_comes_back():
    """Notebook 14: keep_start=False returns the best *trained* step even when the start was better on validation."""
    t = np.arange(3000, dtype=np.float32)
    good = WindowSampler([np.sin(t / 5.0)[None]], context=8, target=4, min_past=8, seed=0)
    bad = lambda: WindowSampler([3.0 * np.cos(t / 2.0)[None]], context=8, target=4, min_past=8, seed=0)  # noqa: E731
    val = good.sample(64)
    torch.manual_seed(1)
    net = Tiny()
    train(ToyAdapter(), net, good, val, TrainConfig(steps=60, batch_size=32, lr=1e-2, eval_every=10, patience=10),
          log=None)                                         # a model that already fits the validation series
    start = snapshot(net)
    harm = TrainConfig(steps=20, batch_size=32, lr=1e-2, eval_every=5, patience=10)
    guarded = train(ToyAdapter(), net, bad(), val, harm, log=None)
    assert guarded.best_step == 0                           # every step is worse: the start comes back
    for k, v in snapshot(net).items():
        torch.testing.assert_close(v, start[k])
    own = train(ToyAdapter(), net, bad(), val, TrainConfig(**{**harm.__dict__, "keep_start": False}), log=None)
    assert own.best_step > 0 and own.best_val_loss > own.val_loss_zero_shot
    assert any(not torch.equal(v, start[k]) for k, v in snapshot(net).items())
