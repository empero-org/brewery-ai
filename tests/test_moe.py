"""MoE: router auxiliary loss, expert-parallel strategy and MoE-aware estimation."""

import types

from brewery_ai.hardware.estimate import TrainShape, estimate_text_memory
from brewery_ai.models.registry import get_model
from brewery_ai.train.config import build_job
from brewery_ai.train.model import configure_moe_aux_loss
from brewery_ai.train.runner import distributed_strategy


def test_configure_moe_aux_loss_sets_router_logits_and_coef():
    cfg = types.SimpleNamespace(output_router_logits=False, router_aux_loss_coef=0.0)
    model = types.SimpleNamespace(config=cfg)
    assert configure_moe_aux_loss(model, 0.01) is True
    assert cfg.output_router_logits is True and cfg.router_aux_loss_coef == 0.01


def test_configure_moe_aux_loss_is_a_no_op_for_dense_models():
    model = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=32))
    assert configure_moe_aux_loss(model, 0.01) is False


def test_moe_aux_loss_only_applies_to_moe_models():
    dense = get_model("Qwen/Qwen3-8B")
    _, report = build_job(model=dense, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"moe_aux_loss": 0.01})
    assert any("mixture-of-experts" in e for e in report["errors"])
    moe = get_model("Qwen/Qwen3.5-35B-A3B")
    job, report = build_job(model=moe, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=192.0, overrides={"moe_aux_loss": 0.01})
    assert not report["errors"]
    assert job.runtime.moe_aux_loss == 0.01


def test_moe_models_shard_with_fsdp_even_when_small():
    assert distributed_strategy("lora", 3.0, 2, is_moe=True) == "fsdp"
    assert distributed_strategy("lora", 3.0, 2, is_moe=False) == "ddp"
    assert distributed_strategy("qlora", 35.0, 2, is_moe=True) == "ddp"


def test_moe_memory_estimate_notes_the_expert_memory():
    moe = get_model("Qwen/Qwen3.5-35B-A3B")
    est = estimate_text_memory(moe, TrainShape("lora", seq_len=1024))
    assert any("every expert" in n for n in est.notes)
