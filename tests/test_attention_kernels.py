"""Attention kernel selection: capability gating, package probes, fallback and config."""

from brewery_ai.hardware import kernels
from brewery_ai.hardware.kernels import attention_support, choose_attention
from brewery_ai.models.registry import get_model
from brewery_ai.train import model as tmodel  # type: ignore[attr-defined]
from brewery_ai.train.config import build_job, validate_job


def test_sdpa_and_eager_always_work():
    assert attention_support("sdpa") == (True, "")
    assert attention_support("eager") == (True, "")


def test_unknown_attention_is_rejected():
    ok, reason = attention_support("flash_attention_9", capability="12.0", installed=True)
    assert not ok and "flash_attention_9" in reason


def test_flash_attention_generations_need_their_gpu():
    assert attention_support("flash_attention_2", capability="8.0", installed=True) == (True, "")
    assert attention_support("flash_attention_3", capability="9.0", installed=True) == (True, "")
    assert attention_support("flash_attention_4", capability="10.0", installed=True) == (True, "")
    ok, reason = attention_support("flash_attention_2", capability="7.5", installed=True)
    assert not ok and "8.0" in reason and "sm_75" in reason
    ok, reason = attention_support("flash_attention_3", capability="8.9", installed=True)
    assert not ok and "9.0" in reason and "sm_89" in reason
    ok, reason = attention_support("flash_attention_4", capability="9.0", installed=True)
    assert not ok and "10.0" in reason and "sm_90" in reason


def test_missing_packages_explain_what_to_install():
    cases = [("flash_attention_2", "flash-attn"), ("flash_attention_3", "flash-attn-3"), ("flash_attention_4", "flash-attn 4"), ("flex_attention", "Triton")]
    for attn, needle in cases:
        ok, reason = attention_support(attn, capability="12.0", installed=False)
        assert not ok and needle in reason


def test_flex_attention_needs_a_cuda_gpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ok, reason = attention_support("flex_attention", installed=True)
    assert not ok and "CUDA" in reason


def test_choose_attention_prefers_the_newest_installed_kernel(monkeypatch):
    monkeypatch.setattr(kernels, "_attention_installed", lambda attn: attn in ("flash_attention_2", "flash_attention_3"))
    assert choose_attention("9.0") == "flash_attention_3"
    assert choose_attention("8.0") == "flash_attention_2"
    assert choose_attention("7.5") == "sdpa"
    monkeypatch.setattr(kernels, "_attention_installed", lambda attn: attn in ("flash_attention_2", "flash_attention_3", "flash_attention_4"))
    assert choose_attention("10.0") == "flash_attention_4"


def test_choose_attention_with_an_explicit_install_map():
    assert choose_attention("10.0", {"flash_attention_4": True, "flash_attention_3": True}) == "flash_attention_4"
    assert choose_attention("10.0", {"flash_attention_3": True}) == "flash_attention_3"
    assert choose_attention("8.0", {"flash_attention_2": True}) == "flash_attention_2"
    assert choose_attention("8.0", {"flash_attention_4": True}) == "sdpa"


def test_resolve_attention_auto_picks_the_best(monkeypatch):
    monkeypatch.setattr(tmodel, "choose_attention", lambda: "flash_attention_3")
    info = get_model("Qwen/Qwen3-8B")
    assert tmodel.resolve_attention("auto", info) == "flash_attention_3"


def test_resolve_attention_uses_the_profile_default():
    info = get_model("Qwen/Qwen3-8B")
    assert info.profile.loading.get("attn_implementation") == "sdpa"
    assert tmodel.resolve_attention(None, info) == "sdpa"


def test_resolve_attention_falls_back_to_sdpa_with_a_warning(monkeypatch, caplog):
    monkeypatch.setattr(tmodel, "attention_support", lambda attn: (False, "flash_attention_4 needs compute capability 10.0 or newer (this GPU is sm_90)"))
    info = get_model("Qwen/Qwen3-8B")
    with caplog.at_level("WARNING"):
        assert tmodel.resolve_attention("flash_attention_4", info) == "sdpa"
    assert any("flash_attention_4" in r.message for r in caplog.records)


def test_resolve_attention_keeps_a_supported_explicit_choice(monkeypatch):
    monkeypatch.setattr(tmodel, "attention_support", lambda attn: (True, ""))
    info = get_model("Qwen/Qwen3-8B")
    assert tmodel.resolve_attention("flash_attention_3", info) == "flash_attention_3"


def test_validate_job_rejects_an_unknown_attention_backend():
    model = get_model("Qwen/Qwen3-8B")
    job, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0)
    assert not report["errors"]
    job.runtime.attn_implementation = "flash_attention_9"
    errors, _ = validate_job(job, model)
    assert any("unknown attention implementation" in e for e in errors)


def test_flex_attention_falls_back_on_consumer_blackwell_with_torch_2_14(monkeypatch):
    monkeypatch.setattr(kernels, "_torch_at_least", lambda major, minor: True)
    ok, reason = attention_support("flex_attention", capability="12.1", installed=True)
    assert not ok and "sdpa" in reason
    assert attention_support("flex_attention", capability="10.0", installed=True) == (True, "")


def test_flex_attention_guard_is_off_before_torch_2_14(monkeypatch):
    monkeypatch.setattr(kernels, "_torch_at_least", lambda major, minor: False)
    assert attention_support("flex_attention", capability="12.1", installed=True) == (True, "")
