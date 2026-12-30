"""Run telemetry: throughput, MFU, peak VRAM and the calibration sample for the estimator."""

import pytest

from brewery_ai.hardware.calibration import load_samples, record_run
from brewery_ai.hardware.estimate import TrainShape
from brewery_ai.models.registry import get_model
from brewery_ai.train import telemetry  # type: ignore[attr-defined]


def test_run_metrics_computes_tflops_and_mfu(monkeypatch):
    monkeypatch.setattr(telemetry, "peak_vram_gb", lambda: 0.0)
    out = telemetry.run_metrics({"train_runtime": 100.0, "total_flos": 6e14, "train_samples_per_second": 12.5}, gpu_tflops=100.0)
    assert out["tflops_per_s"] == pytest.approx(6.0)
    assert out["mfu"] == pytest.approx(0.06)
    assert out["samples_per_s"] == pytest.approx(12.5)
    assert "peak_vram_gb" not in out


def test_run_metrics_reports_peak_vram_when_measured(monkeypatch):
    monkeypatch.setattr(telemetry, "peak_vram_gb", lambda: 7.25)
    out = telemetry.run_metrics({"train_runtime": 10.0, "total_flos": 1e14})
    assert out["peak_vram_gb"] == 7.25
    assert "mfu" not in out


def test_run_metrics_is_empty_for_an_empty_result(monkeypatch):
    monkeypatch.setattr(telemetry, "peak_vram_gb", lambda: 0.0)
    assert telemetry.run_metrics({}) == {}


def test_record_run_skips_unmeasured_runs(tmp_path):
    model = get_model("Qwen/Qwen3-8B")
    shape = TrainShape("lora", seq_len=1024)
    assert record_run("Qwen/Qwen3-8B", "sft", "lora", "b200", model, shape, 0.0, path=tmp_path / "cal.jsonl") is None
    assert not (tmp_path / "cal.jsonl").exists()


def test_record_run_writes_a_calibration_sample(tmp_path):
    model = get_model("Qwen/Qwen3-8B")
    shape = TrainShape("lora", seq_len=1024)
    path = tmp_path / "cal.jsonl"
    sample = record_run("Qwen/Qwen3-8B", "sft", "lora", "b200", model, shape, 12.5, 0.5, 1_000_000, path=path)
    assert sample is not None
    assert sample.measured_mem_gb == 12.5 and sample.predicted_mem_gb > 0
    assert sample.predicted_hours is not None and sample.measured_hours == 0.5
    loaded = load_samples(path)
    assert len(loaded) == 1 and loaded[0].gpu == "b200"


def test_record_calibration_writes_a_sample(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(telemetry, "peak_vram_gb", lambda: 7.5)
    monkeypatch.setattr(telemetry, "current_gpu_key", lambda: "b200")
    job = SimpleNamespace(
        base_model="Qwen/Qwen3-8B", objective="sft", method="lora",
        data=SimpleNamespace(num_train=100, max_seq_len=1024), lora=SimpleNamespace(rank=16),
        optim=SimpleNamespace(optimizer="adamw_8bit"), runtime=SimpleNamespace(precision="bf16"),
    )
    model = get_model("Qwen/Qwen3-8B")
    path = tmp_path / "cal.jsonl"
    sample = telemetry.record_calibration(job, model, {"train_runtime": 3600.0}, path=path)
    assert sample is not None
    assert sample.measured_mem_gb == 7.5 and sample.measured_hours == pytest.approx(1.0)
    assert sample.predicted_mem_gb > 0 and sample.gpu == "b200"
    assert sample.tokens == 102400 and sample.predicted_hours > 0
    assert len(load_samples(path)) == 1
