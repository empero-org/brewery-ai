"""Sequence packing: flat batches, per-sample position ids, flash-attention gate and estimate."""

import pytest
import torch

from brewery_ai.hardware.estimate import TrainShape, estimate_hours
from brewery_ai.hardware.gpus import BY_KEY
from brewery_ai.models.registry import get_model
from brewery_ai.train.config import build_job
from brewery_ai.train.data import PackedCollator
from brewery_ai.train.runner import packing_allowed


def _sample(ids, labels):
    return {"input_ids": ids, "labels": labels}


def test_packed_collator_concatenates_without_padding():
    features = [_sample([1, 2, 3], [-100, 2, 3]), _sample([4, 5], [4, 5])]
    batch = PackedCollator()(features)
    assert batch["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert batch["labels"].tolist() == [[-100, 2, 3, 4, 5]]
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1]]
    assert batch["input_ids"].dtype == torch.long
    assert batch["labels"].dtype == torch.long


def test_packed_collator_resets_positions_for_every_sample():
    features = [_sample([7] * 4, [7] * 4), _sample([8] * 6, [8] * 6), _sample([9] * 2, [9] * 2)]
    batch = PackedCollator()(features)
    assert batch["position_ids"].tolist() == [[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1]]
    assert batch["input_ids"].shape == (1, 12)


def test_packing_is_rejected_for_preference_objectives():
    model = get_model("Qwen/Qwen3-8B")
    _, report = build_job(model=model, project="t", method="lora", objective="dpo", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"packing": True})
    assert any("packing applies to sft and cpt" in e for e in report["errors"])


def test_packing_override_lands_in_runtime():
    model = get_model("Qwen/Qwen3-8B")
    job, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"packing": True})
    assert not report["errors"]
    assert job.runtime.packing is True


def test_packing_needs_a_flash_attention_backend():
    assert packing_allowed(True, "flash_attention_2") is True
    assert packing_allowed(True, "flash_attention_4") is True
    assert packing_allowed(True, "sdpa") is False
    assert packing_allowed(False, "flash_attention_3") is False


def test_packing_speeds_up_the_estimate():
    model = get_model("Qwen/Qwen3-8B")
    tokens = 1_000_000.0
    b200 = BY_KEY["b200"]
    plain = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, b200)[0]
    packed = estimate_hours(model, TrainShape("lora", seq_len=1024, packing=True), tokens, b200)[0]
    assert packed == pytest.approx(plain / 1.2, rel=1e-6)
