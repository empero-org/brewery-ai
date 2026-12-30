"""P3: the new RL/preference objectives are declarable, validated, sized and listed."""

from __future__ import annotations

import pytest

from brewery_ai.models.registry import get_model, summarize
from brewery_ai.train.config import build_job


def make(objective, **kw):
    m = get_model("Qwen/Qwen3-8B")
    args = dict(model=m, project="t", method="lora", objective=objective, train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0)
    args.update(kw)
    return m, *build_job(**args)


@pytest.mark.parametrize("objective", ["kto", "orpo", "rm"])
def test_preference_objectives_build(objective):
    m, job, report = make(objective)
    assert not report["errors"], report["errors"]
    assert job.objective == objective
    assert job.dpo is not None  # the shared preference-beta slot
    assert m.guidelines.objective_allowed(objective)


def test_grpo_builds_with_settings():
    m, job, report = make("grpo", overrides={"rollouts": 8, "kl_beta": 0.02})
    assert not report["errors"], report["errors"]
    assert job.grpo is not None and job.grpo.rollouts == 8 and job.grpo.kl_beta == 0.02


def test_grpo_rejects_tiny_rollouts_and_bad_kl():
    _, job, report = make("grpo", overrides={"rollouts": 1})
    assert any("rollouts" in e for e in report["errors"]), report["errors"]
    _, job, report = make("grpo", overrides={"kl_beta": 5.0})
    assert any("kl_beta" in e for e in report["errors"]), report["errors"]


def test_image_model_still_rejects_rl_objectives():
    m = get_model("Qwen/Qwen-Image-2.1")
    job, report = build_job(model=m, project="t", method="lora", objective="kto", train_path="data/train.jsonl", eval_path=None, num_train=20, vram_gb=24.0)
    assert report["errors"]  # image models are sft-only


def test_summarize_lists_the_new_objectives():
    row = summarize([get_model("Qwen/Qwen3-8B")])[0]
    assert {"sft", "dpo", "kto", "orpo", "rm", "grpo"} <= set(row["objectives"]), row["objectives"]


def test_fsdp_config_plumbing():
    from brewery_ai.train.config import RuntimeSettings, validate_job

    assert "fsdp" in RuntimeSettings.model_fields
    m = get_model("Qwen/Qwen3-8B")
    job, _ = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=100, vram_gb=80.0, overrides={"fsdp": "full_shard"})
    assert job.runtime.fsdp == "full_shard"  # the override is plumbed through
    errors, _ = validate_job(job, m)
    if job.runtime.num_gpus < 2:  # FSDP sharding needs >=2 GPUs
        assert any("FSDP" in e for e in errors), errors
    else:
        assert not any("FSDP" in e for e in errors)