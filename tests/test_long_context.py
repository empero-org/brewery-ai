"""Long context: YaRN RoPE scaling, context-parallel validation and estimator updates."""

import types

import pytest

from brewery_ai.hardware.estimate import TrainShape, estimate_hours, estimate_text_memory
from brewery_ai.hardware.gpus import BY_KEY
from brewery_ai.models.registry import get_model
from brewery_ai.train.config import build_job
from brewery_ai.train.model import apply_rope_scaling


def test_apply_rope_scaling_stretches_the_context_window():
    from transformers import LlamaConfig

    model = types.SimpleNamespace(config=LlamaConfig(max_position_embeddings=128))
    apply_rope_scaling(model, 4.0)
    # transformers 5.27 adds extra keys to the scaling dict; check the values we set, not the shape
    scaling = model.config.rope_scaling
    assert scaling["rope_type"] == "yarn" and scaling["factor"] == 4.0
    assert scaling["original_max_position_embeddings"] == 128
    assert model.config.max_position_embeddings == 512


def test_apply_rope_scaling_needs_a_position_limit():
    model = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=0))
    with pytest.raises(ValueError, match="max_position_embeddings"):
        apply_rope_scaling(model, 2.0)


def test_long_context_settings_are_validated():
    model = get_model("Qwen/Qwen3-8B")
    _, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"rope_scaling": 1.0})
    assert any("greater than 1.0" in e for e in report["errors"])
    _, report = build_job(model=model, project="t", method="lora", objective="dpo", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"rope_scaling": 4.0})
    assert any("cpt and sft" in e for e in report["errors"])
    _, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"context_parallel": 0})
    assert any("context_parallel" in e for e in report["errors"])


def test_long_context_overrides_land_in_runtime():
    model = get_model("Qwen/Qwen3-8B")
    job, report = build_job(model=model, project="t", method="lora", objective="cpt", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"rope_scaling": 4.0, "context_parallel": 2})
    assert not report["errors"]
    assert job.runtime.rope_scaling == 4.0 and job.runtime.context_parallel == 2


def test_context_parallel_splits_the_memory_and_the_time():
    model = get_model("Qwen/Qwen3-8B")
    plain = estimate_text_memory(model, TrainShape("lora", seq_len=1024))
    split = estimate_text_memory(model, TrainShape("lora", seq_len=1024, context_parallel_size=2))
    assert split.breakdown["activations"] == pytest.approx(plain.breakdown["activations"] / 2, rel=1e-9)
    assert split.breakdown["logits"] == pytest.approx(plain.breakdown["logits"] / 2, rel=1e-9)
    assert any("context parallelism" in n for n in split.notes)
    b200 = BY_KEY["b200"]
    tokens = 1_000_000.0
    one = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, b200)[0]
    two = estimate_hours(model, TrainShape("lora", seq_len=1024, context_parallel_size=2), tokens, b200)[0]
    assert two == pytest.approx(one / 2, rel=1e-9)
