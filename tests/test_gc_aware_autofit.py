"""gc-aware sizing: profiles declare loading.gradient_checkpointing false for architectures that
cannot checkpoint; the estimator then scales no-gc activations by a measured safety factor and
autofit sizes the micro-batch for the run that will actually happen.

Found by the real Quark-150M-1M-SFT run: autofit assumed gradient checkpointing, the runner
degraded it off mid-flight, and the micro-batch sized for a checkpointed run spilled ~3 GB into
system memory (Windows fallback) at a 15.22 GB peak.
"""

from brewery_ai.hardware.estimate import TrainShape, autofit, estimate_memory
from brewery_ai.models.registry import find_model
from brewery_ai.train.config import build_job


def test_no_gc_estimate_carries_the_safety_factor():
    m = find_model("Qwen/Qwen3-0.6B")
    on = estimate_memory(m, TrainShape("lora", seq_len=1024, micro_batch=4, gradient_checkpointing=True))
    off = estimate_memory(m, TrainShape("lora", seq_len=1024, micro_batch=4, gradient_checkpointing=False))
    assert off.total_gb > on.total_gb * 1.5
    assert any("safety factor" in n for n in off.notes)
    assert not any("safety factor" in n for n in on.notes)


def test_autofit_honours_the_shape_gc_flag():
    m = find_model("Qwen/Qwen3-0.6B")
    fit_on = autofit(m, TrainShape("lora", seq_len=1024, gradient_checkpointing=True), vram_gb=11.9, effective_batch=32)
    fit_off = autofit(m, TrainShape("lora", seq_len=1024, gradient_checkpointing=False), vram_gb=11.9, effective_batch=32)
    assert fit_on.ok and fit_off.ok
    assert fit_off.micro_batch < fit_on.micro_batch  # honest sizing picks a smaller batch
    assert fit_off.gradient_checkpointing is False
    assert fit_on.gradient_checkpointing is True


def test_quark_profile_declares_no_gc():
    m = find_model("empero-ai/Quark-150M-1M-SFT")
    assert m.profile.loading.get("gradient_checkpointing") is False


def test_build_job_wires_profile_gc_into_shape_runtime_and_fit():
    m = find_model("empero-ai/Quark-150M-1M-SFT")
    job, report = build_job(
        model=m,
        project="t",
        method="lora",
        objective="sft",
        train_path="data/train.jsonl",
        eval_path=None,
        num_train=100,
        vram_gb=11.9,
        overrides={"epochs": 1, "effective_batch": 32, "max_seq_len": 1024},
    )
    assert not report["errors"], report["errors"]
    assert job.runtime.gradient_checkpointing is False
    fit = report.get("fit") or {}
    assert fit.get("gradient_checkpointing") is False
    assert fit.get("micro_batch", 99) <= 4  # mb8 spills (measured 15.22 GB); honest sizing picks smaller
    assert job.optim.micro_batch_size == fit.get("micro_batch")
    assert job.optim.grad_accum >= 1


def test_explicit_override_still_wins():
    m = find_model("empero-ai/Quark-150M-1M-SFT")
    job, report = build_job(
        model=m,
        project="t",
        method="lora",
        objective="sft",
        train_path="data/train.jsonl",
        eval_path=None,
        num_train=100,
        vram_gb=11.9,
        overrides={"gradient_checkpointing": True},
    )
    assert not report["errors"], report["errors"]
    # the override forces gc on at build time; the runner's degradation (and batch resize) is
    # the safety net for models that lie about it
    assert job.runtime.gradient_checkpointing is True