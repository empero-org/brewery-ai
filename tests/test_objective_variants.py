"""SimPO/IPO preference losses and the Dr. GRPO / DAPO advantage variants."""

import pytest
import torch
from pydantic import ValidationError

from brewery_ai.models.registry import get_model
from brewery_ai.train.config import RuntimeSettings, build_job
from brewery_ai.train.grpo import grpo_policy_loss
from brewery_ai.train.rl_losses import dr_grpo_advantage, grpo_advantage, ipo_loss, simpo_loss


def test_simpo_prefers_the_chosen_side_and_has_a_margin():
    chosen = torch.tensor([-1.0, -2.0])
    rejected = torch.tensor([-3.0, -4.0])
    lengths = torch.tensor([10.0, 10.0])
    good, _, _ = simpo_loss(chosen, rejected, lengths, lengths, beta=2.0, gamma=0.5)
    bad, _, _ = simpo_loss(rejected, chosen, lengths, lengths, beta=2.0, gamma=0.5)
    assert good < bad
    wide, _, _ = simpo_loss(chosen, rejected, lengths, lengths, beta=2.0, gamma=5.0)
    assert wide > good


def test_simpo_is_length_normalised():
    one, _, _ = simpo_loss(torch.tensor([-4.0]), torch.tensor([-6.0]), torch.tensor([8.0]), torch.tensor([8.0]), beta=2.0)
    two, _, _ = simpo_loss(torch.tensor([-8.0]), torch.tensor([-12.0]), torch.tensor([16.0]), torch.tensor([16.0]), beta=2.0)
    assert torch.allclose(one, two)


def test_ipo_is_zero_at_the_target_gap_and_quadratic_away_from_it():
    beta = 0.1
    target = 1.0 / (2.0 * beta)
    ref = torch.zeros(1)
    at_target, _, _ = ipo_loss(torch.tensor([target]), torch.tensor([0.0]), ref, ref, beta)
    assert at_target.item() == pytest.approx(0.0, abs=1e-6)
    off, _, _ = ipo_loss(torch.tensor([target + 1.0]), torch.tensor([0.0]), ref, ref, beta)
    assert off.item() == pytest.approx(1.0, rel=1e-5)


def test_dr_grpo_drops_the_std_division():
    rewards = torch.tensor([1.0, 3.0])
    dr = dr_grpo_advantage(rewards, 2)
    grpo = grpo_advantage(rewards, 2)
    assert torch.allclose(dr, torch.tensor([-1.0, 1.0]))
    assert torch.allclose(grpo, torch.tensor([-0.7071, 0.7071]), atol=1e-3)
    assert torch.allclose(dr_grpo_advantage(torch.tensor([2.0, 2.0]), 2), torch.zeros(2))


def test_grpo_policy_loss_loss_types():
    logps = torch.tensor([-1.0, -2.0])
    rewards = torch.tensor([1.0, 3.0])
    loss_g, _ = grpo_policy_loss(logps, None, rewards, 2, 0.0, "grpo")
    loss_d, _ = grpo_policy_loss(logps, None, rewards, 2, 0.0, "dr_grpo")


def test_dapo_drops_constant_groups():
    logps = torch.tensor([-1.0, -2.0, -1.0, -2.0])
    rewards = torch.tensor([1.0, 1.0, 0.0, 2.0])
    loss, metrics = grpo_policy_loss(logps, None, rewards, 2, 0.0, "dapo")
    assert int(metrics["kept_groups"]) == 1
    assert loss.item() > 0
    flat, metrics = grpo_policy_loss(logps, None, torch.ones(4), 2, 0.0, "dapo")
    assert flat.item() == 0.0 and int(metrics["kept_groups"]) == 0


def test_dapo_uniform_groups_keep_a_differentiable_zero_loss():
    logps = torch.tensor([-1.0, -2.0, -1.0, -2.0], requires_grad=True)
    loss, metrics = grpo_policy_loss(logps, None, torch.ones(4), 2, 0.0, 'dapo')
    assert loss.item() == 0.0 and int(metrics['kept_groups']) == 0
    assert loss.requires_grad
    loss.backward()  # the training loop calls this on every update; it must not raise
    assert logps.grad is not None


def test_preference_and_grpo_loss_overrides_land_in_runtime():
    model = get_model("Qwen/Qwen3-8B")
    job, report = build_job(model=model, project="t", method="lora", objective="dpo", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"preference_loss": "simpo", "grpo_loss": "dapo"})
    assert not report["errors"]
    assert job.runtime.preference_loss == "simpo" and job.runtime.grpo_loss == "dapo"
    with pytest.raises(ValidationError):
        RuntimeSettings(preference_loss="nope")
