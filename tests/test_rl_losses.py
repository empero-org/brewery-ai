"""Property tests for the RL loss math (train/rl_losses.py) - pure torch, no model needed."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from brewery_ai.train import rl_losses as RL  # noqa: E402 - after the torch importorskip


def test_kto_loss_baseline_and_grad():
    policy = torch.tensor([-1.0, -2.0], requires_grad=True)
    ref = torch.tensor([-1.0, -2.0])  # policy == ref -> logratio 0
    labels = torch.tensor([1.0, 0.0])
    loss, rewards = RL.kto_loss(policy, ref, labels)
    assert loss.shape == () and rewards.shape == (2,)
    # logratio 0, z0 = 0 -> delta 0 -> loss = -logsigmoid(0) = ln 2
    assert loss.item() == pytest.approx(math.log(2), abs=1e-5)
    loss.backward()
    assert policy.grad is not None


def test_kto_monotonic_desirable():
    ref = torch.tensor([0.0, 0.0])
    labels = torch.tensor([1.0, 0.0])
    low = torch.tensor([-1.0, 0.0])  # desirable ranked below ref
    high = torch.tensor([1.0, 0.0])  # desirable ranked above ref
    l_low, _ = RL.kto_loss(low, ref, labels)
    l_high, _ = RL.kto_loss(high, ref, labels)
    assert l_high < l_low


def test_bradley_terry():
    chosen = torch.tensor([1.0, 2.0], requires_grad=True)
    rejected = torch.tensor([0.0, 0.0])
    loss, acc = RL.bradley_terry_loss(chosen, rejected)
    assert loss.shape == () and acc.item() == 1.0  # both ranked correctly
    loss.backward()
    assert chosen.grad is not None

    _, acc_bad = RL.bradley_terry_loss(torch.tensor([0.0]), torch.tensor([1.0]))
    assert acc_bad.item() == 0.0
    # a correctly-ordered pair scores lower than a reversed one
    good, _ = RL.bradley_terry_loss(torch.tensor([2.0]), torch.tensor([0.0]))
    bad, _ = RL.bradley_terry_loss(torch.tensor([0.0]), torch.tensor([2.0]))
    assert good < bad


def test_orpo_is_reference_free_and_monotonic():
    cl = torch.tensor([3])
    rl = torch.tensor([3])
    chosen = torch.tensor([-1.0], requires_grad=True)
    rejected = torch.tensor([-2.0])
    loss, metrics = RL.orpo_loss(chosen, rejected, cl, rl)
    assert loss.shape == () and set(metrics) == {"nll", "orpo"}
    assert metrics["nll"].item() == pytest.approx(1 / 3, abs=1e-5)  # -(-1)/3
    loss.backward()
    assert chosen.grad is not None  # differentiable without any reference model

    _, m_zero = RL.orpo_loss(torch.tensor([-1.0]), torch.tensor([-1.0]), cl, rl)  # odds ratio 0
    _, m_pos = RL.orpo_loss(torch.tensor([-1.0]), torch.tensor([-3.0]), cl, rl)  # chosen clearly preferred
    assert m_pos["orpo"] < m_zero["orpo"]


def test_orpo_matches_published_odds_ratio():
    """The ORPO term equals the published log-odds-ratio (Hong et al. 2024): (c-r) - (log(1-e^c) - log(1-e^r))."""
    chosen, rejected = torch.tensor([-1.5, -2.0]), torch.tensor([-2.5, -3.0])
    cl, rl = torch.tensor([4, 5]), torch.tensor([4, 5])
    _, m = RL.orpo_loss(chosen, rejected, cl, rl, alpha=1.0)
    c, r = chosen / cl, rejected / rl
    log_odds = (c - r) - (torch.log1p(-torch.exp(c)) - torch.log1p(-torch.exp(r)))
    expected = -torch.nn.functional.logsigmoid(log_odds).mean()
    assert m["orpo"].item() == pytest.approx(expected.item(), abs=1e-6)


def test_orpo_loss_is_nll_plus_alpha_times_orpo():
    chosen, rejected = torch.tensor([-1.0, -1.5]), torch.tensor([-2.0, -2.5])
    cl, rl = torch.tensor([3, 4]), torch.tensor([3, 4])
    loss, m = RL.orpo_loss(chosen, rejected, cl, rl, alpha=0.3)
    assert loss.item() == pytest.approx((m["nll"] + 0.3 * m["orpo"]).item(), abs=1e-6)
    assert m["nll"].item() == pytest.approx(-(chosen / cl).mean().item(), abs=1e-6)  # length-normalised chosen NLL


def test_orpo_prefers_chosen_over_rejected():
    cl = rl = torch.tensor([3])
    _, preferred = RL.orpo_loss(torch.tensor([-1.0]), torch.tensor([-2.0]), cl, rl)  # chosen has the higher logprob
    _, reversed_ = RL.orpo_loss(torch.tensor([-2.0]), torch.tensor([-1.0]), cl, rl)
    assert preferred["orpo"] < reversed_["orpo"]


def test_orpo_gradient_direction():
    # raising the chosen logprob lowers the loss; raising the rejected logprob raises it
    chosen = torch.tensor([-1.0], requires_grad=True)
    rejected = torch.tensor([-2.0], requires_grad=True)
    loss, _ = RL.orpo_loss(chosen, rejected, torch.tensor([3]), torch.tensor([3]), alpha=1.0)
    loss.backward()
    assert chosen.grad.item() < 0
    assert rejected.grad.item() > 0


def test_orpo_alpha_scales_the_preference_term():
    chosen, rejected = torch.tensor([-1.0]), torch.tensor([-2.0])
    cl = rl = torch.tensor([3])
    _, m = RL.orpo_loss(chosen, rejected, cl, rl, alpha=1.0)
    loss0, _ = RL.orpo_loss(chosen, rejected, cl, rl, alpha=0.0)
    loss2, _ = RL.orpo_loss(chosen, rejected, cl, rl, alpha=2.0)
    assert loss0.item() == pytest.approx(m["nll"].item(), abs=1e-6)  # alpha=0 -> pure NLL
    assert loss2.item() == pytest.approx((m["nll"] + 2.0 * m["orpo"]).item(), abs=1e-6)


def test_orpo_odds_correction_vanishes_for_tiny_probs():
    # for very small length-normalised probs, log(1-p) -> 0, so the odds-ratio reduces to the plain
    # margin c - r (the first-order approximation the implementation used before the cross-check)
    chosen, rejected = torch.tensor([-30.0]), torch.tensor([-31.0])
    cl = rl = torch.tensor([2])
    _, m = RL.orpo_loss(chosen, rejected, cl, rl, alpha=1.0)
    c, r = chosen / cl, rejected / rl
    plain = -torch.nn.functional.logsigmoid(c - r).mean()
    assert m["orpo"].item() == pytest.approx(plain.item(), abs=1e-4)


def test_grpo_advantage_groups():
    rewards = torch.tensor([1.0, 3.0, 2.0, 4.0])  # two groups of two
    adv = RL.grpo_advantage(rewards, group_size=2)
    assert adv.shape == (4,)
    assert adv[:2].mean().item() == pytest.approx(0.0, abs=1e-5)  # centred per group
    assert adv[2:].mean().item() == pytest.approx(0.0, abs=1e-5)
    assert adv[1] > adv[0] and adv[3] > adv[2]  # higher reward -> higher advantage
    with pytest.raises(ValueError):
        RL.grpo_advantage(rewards, 0)

def test_grpo_advantage_stays_zero_mean_with_large_rewards_and_small_spread():
    """Regression: large rewards with a tiny spread must still centre exactly per group.

    float32 loses the low bits of (r - mean) when the rewards are large and the spread is
    small; dividing that error by the small std amplified it to ~1e-4, so the advantages
    were no longer zero-mean - the group-relative baseline that GRPO depends on.
    """
    rewards = torch.tensor([5.6875, 5.6796875, 5.6791220527629065])
    adv = RL.grpo_advantage(rewards, group_size=3)
    assert adv.reshape(-1, 3).mean(dim=1).abs().max().item() == pytest.approx(0.0, abs=1e-6)

def test_grpo_advantage_output_dtype_is_float32():
    rewards = torch.tensor([1.0, 2.0], dtype=torch.float64)
    assert RL.grpo_advantage(rewards, group_size=2).dtype is torch.float32


def test_policy_gradient_loss():
    logprobs = torch.tensor([-0.5, -1.0], requires_grad=True)
    adv = torch.tensor([1.0, -1.0])
    loss = RL.policy_gradient_loss(logprobs, adv)
    assert loss.shape == ()
    loss.backward()
    assert logprobs.grad is not None

    with pytest.raises(ValueError):
        RL.policy_gradient_loss(logprobs, torch.tensor([1.0]))  # shape mismatch

    ref = torch.tensor([-0.6, -0.9])
    assert RL.policy_gradient_loss(logprobs, adv, ref_logprobs=ref, beta=0.1).shape == ()


def test_grpo_policy_loss_wires_advantage_and_kl():
    from brewery_ai.train.grpo import grpo_policy_loss

    policy = torch.tensor([-1.0, -2.0, -1.5, -2.5], requires_grad=True)  # 2 prompts x 2 rollouts
    ref = torch.tensor([-1.0, -2.0, -1.5, -2.5])
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0])
    loss, metrics = grpo_policy_loss(policy, ref, rewards, rollouts=2, kl_beta=0.1)
    assert loss.shape == () and {"advantage_mean", "kl"} <= set(metrics)
    loss.backward()
    assert policy.grad is not None
    # no reference -> kl reports zero, still differentiable
    loss2, m2 = grpo_policy_loss(policy, None, rewards, rollouts=2, kl_beta=0.0)
    assert loss2.shape == () and float(m2["kl"]) == 0.0


def test_score_rollouts():
    from brewery_ai.train.grpo import score_rollouts
    from brewery_ai.verifiers import FormatVerifier

    assert score_rollouts(["p", "p"], ["has 42", "no digits"], FormatVerifier(regex=r"\d+")).tolist() == [1.0, 0.0]
    assert score_rollouts(["p1", "p2"], ["a1", "a2"], None, reward_fn=lambda p, c: float(c == "a1")).tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        score_rollouts(["p"], ["c"], None, None)  # needs a scorer


def test_contrastive_loss_prefers_matching_pairs():
    e = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    far = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    loss_match = RL.contrastive_loss(e, e.clone(), temperature=0.1)
    loss_mismatch = RL.contrastive_loss(e, far, temperature=0.1)
    assert loss_match.shape == () and loss_match < loss_mismatch


def test_contrastive_loss_gradients_and_explicit_negatives():
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    RL.contrastive_loss(a, p, temperature=0.1).backward()
    assert a.grad is not None
    neg = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])  # [K, D] shared negatives
    assert RL.contrastive_loss(a.detach(), p.detach(), negatives=neg, temperature=0.1).shape == ()