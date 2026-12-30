"""Memory tuning: allocator defaults, activation offload, optimizer fallbacks and guidelines."""

import sys
import types

import torch

from brewery_ai.hardware.kernels import allocator_env
from brewery_ai.models.registry import get_model
from brewery_ai.train.compile_safe import make_compile_safe_trainer_class
from brewery_ai.train.config import build_job
from brewery_ai.train.memory import saved_tensor_offload
from brewery_ai.train.runner import usable_optimizer


def test_allocator_env_only_on_cuda():
    assert allocator_env(True) == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert allocator_env(False) == {}


def test_usable_optimizer_falls_back_when_schedulefree_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "schedulefree", None)
    assert usable_optimizer("schedule_free_adamw") == "adamw_torch_fused"
    monkeypatch.setitem(sys.modules, "schedulefree", types.ModuleType("schedulefree"))
    assert usable_optimizer("schedule_free_adamw") == "schedule_free_adamw"


def test_usable_optimizer_falls_back_when_bitsandbytes_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    assert usable_optimizer("adamw_8bit") == "adamw_torch"
    assert usable_optimizer("paged_lion_8bit") == "adamw_torch"
    assert usable_optimizer("lion_32bit") == "adamw_torch"
    monkeypatch.setitem(sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes"))
    assert usable_optimizer("adamw_8bit") == "adamw_8bit"
    assert usable_optimizer("lion_32bit") == "lion_32bit"
    assert usable_optimizer("adamw_torch_fused") == "adamw_torch_fused"


def test_saved_tensor_offload_keeps_gradients():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 4, device=device, requires_grad=True)
    with saved_tensor_offload():
        y = (x * x).sum()
    y.backward()
    assert torch.allclose(x.grad, 2 * x)


def test_compile_safe_trainer_handles_offloading():
    cls = make_compile_safe_trainer_class()
    assert "compute_loss" in cls.__dict__
    assert "_offload_saved" in cls.compute_loss.__code__.co_consts


def test_guidelines_allow_schedulefree_and_lion():
    model = get_model("Qwen/Qwen3-8B")
    opts = model.guidelines.for_method("lora", "sft").optimizers
    assert "schedule_free_adamw" in opts and "lion_32bit" in opts
    job, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"optimizer": "schedule_free_adamw"})
    assert not report["errors"]


def test_activation_offload_override_lands_in_runtime():
    model = get_model("Qwen/Qwen3-8B")
    job, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"activation_offload": True})
    assert not report["errors"] and job.runtime.activation_offload is True
