"""Property-based checks for the pure RL/preference losses (no GPU, no model)."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from brewery_ai.train.rl_losses import (
    bradley_terry_loss,
    contrastive_loss,
    grpo_advantage,
    ipo_loss,
    kto_loss,
    orpo_loss,
    policy_gradient_loss,
    simpo_loss,
)

floats = st.floats(min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False)
logps = st.lists(st.floats(min_value=-8.0, max_value=0.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=8)
lengths = st.lists(st.integers(min_value=1, max_value=64), min_size=1, max_size=8)


def _t(values):
    return torch.tensor(values, dtype=torch.float32)


@settings(max_examples=40, deadline=None)
@given(logps, logps, st.lists(st.integers(min_value=0, max_value=1), min_size=1, max_size=8), st.floats(min_value=0.01, max_value=2.0))
def test_kto_loss_is_finite_and_non_negative(policy, ref, labels, beta):
    n = min(len(policy), len(ref), len(labels))
    loss, rewards = kto_loss(_t(policy[:n]), _t(ref[:n]), _t(labels[:n]), beta=beta)
    assert torch.isfinite(loss) and float(loss) >= 0.0
    assert rewards.shape == (n,)


@settings(max_examples=40, deadline=None)
@given(st.lists(floats, min_size=1, max_size=8), st.lists(floats, min_size=1, max_size=8))
def test_bradley_terry_loss_is_finite_and_accuracy_in_range(chosen, rejected):
    n = min(len(chosen), len(rejected))
    loss, acc = bradley_terry_loss(_t(chosen[:n]), _t(rejected[:n]))
    assert torch.isfinite(loss) and float(loss) >= 0.0
    assert 0.0 <= float(acc) <= 1.0


@settings(max_examples=40, deadline=None)
@given(logps, logps, lengths, lengths, st.floats(min_value=0.01, max_value=1.0))
def test_orpo_loss_is_finite(chosen, rejected, clen, rlen, alpha):
    n = min(len(chosen), len(rejected), len(clen), len(rlen))
    loss, parts = orpo_loss(_t(chosen[:n]), _t(rejected[:n]), _t(clen[:n]), _t(rlen[:n]), alpha=alpha)
    assert torch.isfinite(loss) and float(loss) >= 0.0
    assert set(parts) == {"nll", "orpo"}


@settings(max_examples=40, deadline=None)
@given(st.lists(floats, min_size=1, max_size=16), st.integers(min_value=1, max_value=4))
def test_grpo_advantage_is_zero_mean_per_group(rewards, group_size):
    n = (len(rewards) // group_size) * group_size
    if n == 0:
        return
    adv = grpo_advantage(_t(rewards[:n]), group_size)
    assert adv.shape == (n,)
    assert torch.isfinite(adv).all()
    grouped = adv.reshape(-1, group_size)
    assert torch.allclose(grouped.mean(dim=1), torch.zeros(grouped.shape[0]), atol=1e-4)


@settings(max_examples=40, deadline=None)
@given(logps, logps, lengths, lengths)
def test_simpo_and_ipo_losses_are_finite(chosen, rejected, clen, rlen):
    n = min(len(chosen), len(rejected), len(clen), len(rlen))
    c, r, cl, rl = _t(chosen[:n]), _t(rejected[:n]), _t(clen[:n]), _t(rlen[:n])
    simpo, _, _ = simpo_loss(c, r, cl, rl)
    ipo, _, _ = ipo_loss(c, r, c, r)
    assert torch.isfinite(simpo) and float(simpo) >= 0.0
    assert torch.isfinite(ipo) and float(ipo) >= 0.0


@settings(max_examples=40, deadline=None)
@given(st.lists(floats, min_size=1, max_size=8), st.lists(floats, min_size=1, max_size=8), st.floats(min_value=0.0, max_value=1.0))
def test_policy_gradient_loss_is_finite_and_checks_shapes(logprobs, advantages, beta):
    n = min(len(logprobs), len(advantages))
    lp, adv = _t(logprobs[:n]), _t(advantages[:n])
    loss = policy_gradient_loss(lp, adv, ref_logprobs=lp, beta=beta)
    assert torch.isfinite(loss)
    with pytest.raises(ValueError):
        policy_gradient_loss(lp, _t(advantages[: n - 1] if n > 1 else [1.0, 2.0]))


@settings(max_examples=30, deadline=None)
@given(st.integers(min_value=2, max_value=6), st.integers(min_value=2, max_value=8), st.floats(min_value=0.01, max_value=1.0))
def test_contrastive_loss_is_finite(batch, dim, temperature):
    anchor = torch.randn(batch, dim)
    positive = torch.randn(batch, dim)
    loss = contrastive_loss(anchor, positive, temperature=temperature)
    assert torch.isfinite(loss) and float(loss) >= 0.0
    neg = torch.randn(3, dim)
    loss2 = contrastive_loss(anchor, positive, negatives=neg, temperature=temperature)
    assert torch.isfinite(loss2) and float(loss2) >= 0.0
