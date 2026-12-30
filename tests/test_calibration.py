"""Estimator calibration harness: the record, the error report, and persistence.

Pure/unit-tested here; filling samples with real measured values needs GPU runs (hardware-blocked,
see the module docstring).
"""

from __future__ import annotations

import json

import pytest

from brewery_ai.hardware.calibration import CalibrationSample, calibration_report, load_samples, record_sample


def _sample(pred, meas, **kw):
    base = dict(model_id="m", objective="sft", method="lora", gpu="g", predicted_mem_gb=pred, measured_mem_gb=meas)
    base.update(kw)  # let a test override any field
    return CalibrationSample(**base)


def test_sample_errors_and_direction():
    s = _sample(20.0, 25.0)
    assert s.mem_error_gb == 5.0
    assert s.mem_error_pct == pytest.approx(20.0)  # 5 / 25
    assert s.over_predicted is False  # under-predicted -> OOM risk
    assert _sample(30.0, 25.0).over_predicted is True  # over-predicted -> safe


def test_report_empty():
    assert calibration_report([]) == {"count": 0}


def test_report_metrics():
    rep = calibration_report([_sample(20.0, 25.0), _sample(30.0, 25.0)])  # one under, one over; both 5 GB off
    assert rep["count"] == 2
    assert rep["mem_mae_gb"] == 5.0 and rep["mem_max_err_gb"] == 5.0
    assert rep["over_predicted"] == 1 and rep["under_predicted"] == 1
    assert "time_mae_hours" not in rep  # no timed samples


def test_report_includes_time_when_present():
    rep = calibration_report([_sample(20.0, 25.0, predicted_hours=2.0, measured_hours=3.0)])
    assert rep["time_count"] == 1 and rep["time_mae_hours"] == 1.0


def test_persistence_roundtrip(tmp_path):
    path = tmp_path / "calib.jsonl"
    record_sample(_sample(20.0, 25.0), path)
    record_sample(_sample(30.0, 28.0, objective="dpo", notes="x"), path)
    loaded = load_samples(path)
    assert len(loaded) == 2
    assert loaded[0].measured_mem_gb == 25.0 and loaded[1].objective == "dpo" and loaded[1].notes == "x"


def test_load_missing_file_is_empty(tmp_path):
    assert load_samples(tmp_path / "nope.jsonl") == []


def test_load_samples_ignores_unknown_keys(tmp_path):
    path = tmp_path / "calib.jsonl"
    path.write_text(json.dumps({"model_id": "m", "objective": "sft", "method": "lora", "gpu": "g", "predicted_mem_gb": 1.0, "measured_mem_gb": 2.0, "ts": "2026-01-01"}) + chr(10), encoding="utf-8")
    loaded = load_samples(path)
    assert len(loaded) == 1 and loaded[0].measured_mem_gb == 2.0


def test_factors_prefer_the_same_model_and_use_median():
    from brewery_ai.hardware.calibration import calibration_factors

    samples = [
        _sample(10.0, 5.0, model_id="Qwen/Qwen3-8B"),
        _sample(10.0, 6.0, model_id="Qwen/Qwen3-8B"),
        _sample(10.0, 20.0, model_id="other/model"),
    ]
    f = calibration_factors(samples, model_id="Qwen/Qwen3-8B", objective="sft", method="lora")
    assert f["count"] == 2 and f["matched"] == "model+objective+method"
    assert f["mem_factor"] == pytest.approx(0.55)  # median of 0.5 and 0.6
    assert f["time_factor"] == 1.0 and f["time_count"] == 0


def test_factors_fall_back_to_all_samples_and_time_median():
    from brewery_ai.hardware.calibration import calibration_factors

    samples = [
        _sample(10.0, 4.0, model_id="a", predicted_hours=2.0, measured_hours=1.0),
        _sample(10.0, 8.0, model_id="b", predicted_hours=2.0, measured_hours=3.0),
        _sample(10.0, 6.0, model_id="c", predicted_hours=2.0, measured_hours=1.5),
    ]
    f = calibration_factors(samples, model_id="unknown/model", objective="sft", method="lora")
    assert f["matched"] == "all" and f["count"] == 3
    assert f["mem_factor"] == pytest.approx(0.6)
    assert f["time_factor"] == pytest.approx(0.75)  # median of 0.5, 1.5, 0.75
    assert f["time_count"] == 3


def test_factors_empty_are_neutral():
    from brewery_ai.hardware.calibration import calibration_factors

    assert calibration_factors([])["mem_factor"] == 1.0
    assert calibration_factors([])["count"] == 0

# -- device scoping ------------------------------------------------------------

def test_factors_do_not_leak_across_devices():
    """A factor measured on one GPU must not be applied to a different one.

    A Spark is ~10x slower per token than the estimator assumes, so its time factor
    would inflate an H100 estimate by the same amount - and the price with it.
    """
    from brewery_ai.hardware.calibration import calibration_factors

    samples = [
        _sample(10.0, 5.0, model_id="Qwen/Qwen3-8B", gpu="spark",
                predicted_hours=1.0, measured_hours=10.0),
    ]
    same = calibration_factors(samples, model_id="Qwen/Qwen3-8B", objective="sft", method="lora", gpu="spark")
    assert same["count"] == 1
    assert same["mem_factor"] == pytest.approx(0.5)
    assert same["time_factor"] == pytest.approx(10.0)

    other = calibration_factors(samples, model_id="Qwen/Qwen3-8B", objective="sft", method="lora", gpu="h100")
    assert other["count"] == 0
    assert other["mem_factor"] == 1.0
    assert other["time_factor"] == 1.0
    assert other["matched"] == "none"

def test_factors_prefer_the_same_device_when_both_are_present():
    from brewery_ai.hardware.calibration import calibration_factors

    samples = [
        _sample(10.0, 5.0, model_id="Qwen/Qwen3-8B", gpu="spark"),
        _sample(10.0, 9.0, model_id="Qwen/Qwen3-8B", gpu="h100"),
    ]
    f = calibration_factors(samples, model_id="Qwen/Qwen3-8B", objective="sft", method="lora", gpu="h100")
    assert f["count"] == 1
    assert f["mem_factor"] == pytest.approx(0.9)  # only the h100 sample
    assert f["gpu"] == "h100"

def test_legacy_unknown_samples_apply_to_an_unknown_device_but_not_to_a_known_one():
    """A log from before device keys existed stays usable on the box that wrote it."""
    from brewery_ai.hardware.calibration import calibration_factors

    samples = [_sample(10.0, 5.0, gpu="unknown")]

    unknown = calibration_factors(samples, gpu="unknown")
    assert unknown["count"] == 1
    assert unknown["mem_factor"] == pytest.approx(0.5)

    known = calibration_factors(samples, gpu="h100")
    assert known["count"] == 0
    assert known["mem_factor"] == 1.0

def test_factors_without_a_requested_device_still_use_everything():
    """With nothing to scope by, the old behaviour is the only option."""
    from brewery_ai.hardware.calibration import calibration_factors

    samples = [_sample(10.0, 5.0, gpu="spark"), _sample(10.0, 8.0, gpu="h100")]
    f = calibration_factors(samples)
    assert f["count"] == 2
    assert f["mem_factor"] == pytest.approx(0.65)

def test_report_breaks_the_samples_down_by_device():
    """The report should say which device each measurement came from."""
    from brewery_ai.hardware.calibration import calibration_report

    report = calibration_report([
        _sample(10.0, 5.0, gpu="spark"),
        _sample(10.0, 8.0, gpu="h100"),
        _sample(10.0, 6.0, gpu="spark"),
    ])
    assert report["by_gpu"]["spark"]["count"] == 2
    assert report["by_gpu"]["h100"]["count"] == 1


def test_calibrate_cli_reports_and_handles_missing_log(tmp_path, capsys):
    from brewery_ai import cli

    assert cli.main(["calibrate", "--path", str(tmp_path / "none.jsonl")]) == 0
    assert "no calibration samples yet" in capsys.readouterr().out

    path = tmp_path / "cal.jsonl"
    record_sample(_sample(10.0, 5.0, model_id="Qwen/Qwen3-8B"), path)
    assert cli.main(["calibrate", "--path", str(path)]) == 0
    out = capsys.readouterr().out
    assert "samples: 1" in out and "global factor: memory x0.50" in out and "Qwen/Qwen3-8B" in out
    assert cli.main(["calibrate", "--path", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["report"]["count"] == 1


def test_estimate_uses_calibration_when_present(tmp_path, capsys, monkeypatch):
    from brewery_ai import cli
    from brewery_ai.hardware import calibration as cal_mod
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    job, report = build_job(
        model=get_model("Qwen/Qwen3-8B"), project="t", method="lora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=100, bf16=True,
        overrides={"max_seq_len": 1024, "epochs": 1, "micro_batch_size": 1, "effective_batch": 8},
    )
    assert report["errors"] == [], report["errors"]
    job.job_id = "est-cal"
    job.save(tmp_path / "job.yaml")
    cal_path = tmp_path / "calibration.jsonl"
    record_sample(_sample(10.0, 5.0, model_id="Qwen/Qwen3-8B", gpu="b200", predicted_hours=2.0, measured_hours=1.0), cal_path)
    monkeypatch.setattr(cal_mod, "calibration_path", lambda: cal_path)

    assert cli.main(["estimate", str(tmp_path / "job.yaml"), "--gpu", "b200"]) == 0
    out = capsys.readouterr().out
    assert "calibrated x0.50" in out and "raw" in out
    assert "calibrated x0.50 from 1 timed run" in out

    assert cli.main(["estimate", str(tmp_path / "job.yaml"), "--gpu", "b200", "--no-calibration"]) == 0
    assert "calibrated" not in capsys.readouterr().out

def test_estimate_does_not_apply_another_devices_calibration(tmp_path, capsys, monkeypatch):
    """A factor measured on one GPU must not be applied to a different one."""
    from brewery_ai import cli
    from brewery_ai.hardware import calibration as cal_mod
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    job, report = build_job(
        model=get_model("Qwen/Qwen3-8B"), project="t", method="lora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=100, bf16=True,
        overrides={"max_seq_len": 1024, "epochs": 1, "micro_batch_size": 1, "effective_batch": 8},
    )
    assert report["errors"] == [], report["errors"]
    job.job_id = "est-cal-other"
    job.save(tmp_path / "job.yaml")
    cal_path = tmp_path / "calibration.jsonl"
    # measured on a Spark, quoted for a B200
    record_sample(_sample(10.0, 5.0, model_id="Qwen/Qwen3-8B", gpu="spark", predicted_hours=2.0, measured_hours=1.0), cal_path)
    monkeypatch.setattr(cal_mod, "calibration_path", lambda: cal_path)

    assert cli.main(["estimate", str(tmp_path / "job.yaml"), "--gpu", "b200"]) == 0
    out = capsys.readouterr().out
    assert "calibrated x0.50" not in out, "the other device's factor must not be applied"
    assert "no calibration for this GPU" in out


def test_calibrate_cli_handles_a_log_with_only_legacy_samples(tmp_path, capsys):
    from brewery_ai import cli

    path = tmp_path / "legacy.jsonl"
    record_sample(_sample(10.0, 5.0, basis="v1"), path)
    assert cli.main(["calibrate", "--path", str(path)]) == 0
    out = capsys.readouterr().out
    assert "1 older sample(s) ignored" in out and "current basis" in out


def test_calibrate_cli_counts_only_current_basis_samples(tmp_path, capsys):
    from brewery_ai import cli

    path = tmp_path / "cal.jsonl"
    record_sample(_sample(10.0, 5.0, model_id="m", basis="v1"), path)
    record_sample(_sample(10.0, 5.0, model_id="m"), path)
    assert cli.main(["calibrate", "--path", str(path)]) == 0
    out = capsys.readouterr().out
    assert "samples: 1 (" in out
    assert "1 older sample(s) ignored" in out
    assert "m: 1 run(s)" in out


def test_estimate_prints_the_memory_notes(tmp_path, capsys):
    from brewery_ai import cli
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    data = tmp_path / "train.jsonl"
    rows = [{"messages": [{"role": "user", "content": "hi " * 40}, {"role": "assistant", "content": "ok " * 40}]} for _ in range(10)]
    data.write_text(chr(10).join(json.dumps(r) for r in rows), encoding="utf-8")
    job, report = build_job(
        model=get_model("Qwen/Qwen3-8B"), project="t", method="lora", objective="sft",
        train_path=str(data), eval_path=None, num_train=10, bf16=True,
        overrides={"max_seq_len": 1024, "epochs": 1, "micro_batch_size": 1, "effective_batch": 8},
    )
    assert report["errors"] == [], report["errors"]
    job.job_id = "est-notes"
    job.save(tmp_path / "job.yaml")
    assert cli.main(["estimate", str(tmp_path / "job.yaml"), "--gpu", "b200", "--no-calibration"]) == 0
    out = capsys.readouterr().out
    assert "note: activations and logits are sized for ~" in out