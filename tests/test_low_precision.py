"""Low-precision training formats: capability gating, fallback, config and estimator."""

import pytest

from brewery_ai.hardware.estimate import TrainShape, estimate_hours
from brewery_ai.hardware.gpus import BY_KEY
from brewery_ai.hardware.kernels import LOW_PRECISION, float8_recipe, low_precision_support
from brewery_ai.models.registry import get_model
from brewery_ai.train import model as tmodel  # type: ignore[attr-defined]
from brewery_ai.train.config import build_job


def _make(precision, method="lora", model_id="Qwen/Qwen3-8B", num_train=1000, vram_gb=80.0):
    return build_job(
        model=get_model(model_id),
        project="t",
        method=method,
        objective="sft",
        train_path="data/train.jsonl",
        eval_path=None,
        num_train=num_train,
        vram_gb=vram_gb,
        overrides={"precision": precision},
    )


def test_fp8_needs_ada_or_newer_and_torchao():
    assert low_precision_support("fp8", capability="8.9", has_torchao=True) == (True, "")
    assert low_precision_support("fp8", capability="12.0", has_torchao=True) == (True, "")
    ok, reason = low_precision_support("fp8", capability="8.0", has_torchao=True)
    assert not ok and "8.9" in reason and "sm_80" in reason
    ok, reason = low_precision_support("fp8", capability="12.0", has_torchao=False)
    assert not ok and "torchao" in reason


def test_mx_and_nvfp4_need_blackwell():
    assert low_precision_support("mxfp8", capability="10.0", has_torchao=True, has_qat=True) == (True, "")
    assert low_precision_support("nvfp4", capability="12.0", has_torchao=True, has_qat=True) == (True, "")
    for precision in ("mxfp8", "nvfp4"):
        ok, reason = low_precision_support(precision, capability="9.0", has_torchao=True, has_qat=True)
        assert not ok and "10.0" in reason and "sm_90" in reason
    # a torchao without QAT support still fails with the qat message
    ok, reason = low_precision_support("mxfp8", capability="10.0", has_torchao=True, has_qat=False)
    assert not ok and "quantisation-aware" in reason


def test_low_precision_needs_a_cuda_gpu_and_a_known_format(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ok, reason = low_precision_support("fp8", has_torchao=True)
    assert not ok and "CUDA" in reason
    ok, reason = low_precision_support("int3", capability="12.0", has_torchao=True)
    assert not ok and "int3" in reason


def test_resolve_precision_falls_back_to_bf16_when_unsupported(monkeypatch):
    monkeypatch.setattr(tmodel, "device_info", lambda: {"device": "cuda", "count": 1, "bf16": True})
    monkeypatch.setattr(tmodel, "low_precision_support", lambda p: (False, "needs compute capability 10.0 or newer (this GPU is sm_80)"))
    info = get_model("Qwen/Qwen3-8B")
    assert tmodel.resolve_precision("nvfp4", info) == "bf16"
    assert tmodel.resolve_precision("fp8", info) == "bf16"


def test_resolve_precision_keeps_supported_low_precision(monkeypatch):
    monkeypatch.setattr(tmodel, "device_info", lambda: {"device": "cuda", "count": 1, "bf16": True})
    monkeypatch.setattr(tmodel, "low_precision_support", lambda p: (True, ""))
    info = get_model("Qwen/Qwen3-8B")
    assert tmodel.resolve_precision("fp8", info) == "fp8"
    assert tmodel.resolve_precision("mxfp8", info) == "mxfp8"
    assert tmodel.resolve_precision("nvfp4", info) == "nvfp4"


def test_low_precision_formats_keep_bf16_storage():
    import torch

    for precision in LOW_PRECISION:
        assert tmodel.torch_dtype(precision) == torch.bfloat16


def test_qlora_and_image_reject_low_precision():
    _, report = _make("fp8", method="qlora")
    assert any("QLoRA" in e for e in report["errors"])
    _, report = _make("nvfp4", model_id="Qwen/Qwen-Image-2.1", num_train=20, vram_gb=24.0)
    assert any("image" in e for e in report["errors"])


def test_fp8_lora_job_is_accepted():
    job, report = _make("fp8")
    assert not report["errors"] and job.runtime.precision == "fp8"


def test_fp8_estimate_is_faster_only_on_fp8_capable_gpus():
    model = get_model("Qwen/Qwen3-8B")
    tokens = 1_000_000.0
    b200, a100 = BY_KEY["b200"], BY_KEY["a100_80"]
    bf16_b200 = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, b200)[0]
    fp8_b200 = estimate_hours(model, TrainShape("lora", seq_len=1024, precision="fp8"), tokens, b200)[0]
    assert fp8_b200 == pytest.approx(bf16_b200 / 1.5, rel=1e-6)
    bf16_a100 = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, a100)[0]
    fp8_a100 = estimate_hours(model, TrainShape("lora", seq_len=1024, precision="fp8"), tokens, a100)[0]
    assert fp8_a100 == pytest.approx(bf16_a100, rel=1e-6)


def test_float8_recipe_is_rowwise_only_on_hopper_and_datacenter_blackwell():
    assert float8_recipe("9.0") == "rowwise"
    assert float8_recipe("10.0") == "rowwise"
    assert float8_recipe("8.9") == "tensorwise"
    assert float8_recipe("12.0") == "tensorwise"
    assert float8_recipe(None) == "tensorwise"


def test_qat_formats_do_not_promise_a_speedup():
    model = get_model("Qwen/Qwen3-8B")
    tokens = 1_000_000.0
    b200 = BY_KEY["b200"]
    bf16 = estimate_hours(model, TrainShape("lora", seq_len=1024), tokens, b200)[0]
    qat = estimate_hours(model, TrainShape("lora", seq_len=1024, precision="nvfp4"), tokens, b200)[0]
    assert qat == pytest.approx(bf16 / 0.95, rel=1e-6)
