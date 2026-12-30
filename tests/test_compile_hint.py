"""--compile ROI hint: shown for long runs in estimate and train, hidden for short/compiled jobs."""

from __future__ import annotations

from brewery_ai import cli  # type: ignore[attr-defined]
from brewery_ai.models.registry import get_model
from brewery_ai.train.config import build_job, compile_hint, compile_hint_for_job


def _job(num_train=10000, **overrides):
    job, report = build_job(
        model=get_model("Qwen/Qwen3-8B"), project="t", method="lora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=num_train, bf16=True,
        overrides={"max_seq_len": 1024, "epochs": 2, "micro_batch_size": 1, "effective_batch": 8, **overrides},
    )
    assert report["errors"] == [], report["errors"]
    return job


def test_compile_hint_threshold_and_content():
    assert compile_hint(None) is None
    assert compile_hint(1599) is None
    hint = compile_hint(1600)
    assert hint is not None
    assert "--compile" in hint and "0.70" in hint and "0.50" in hint and "29%" in hint and "327" in hint


def test_compile_hint_for_job_respects_flag_and_length():
    long_job = _job()
    assert long_job.runtime.compile is False
    assert compile_hint_for_job(long_job) is not None
    short_job = _job(num_train=32, epochs=1, effective_batch=16)
    assert compile_hint_for_job(short_job) is None
    compiled = _job()
    compiled.runtime.compile = True
    assert compiled.runtime.compile is True
    assert compile_hint_for_job(compiled) is None


def test_estimate_prints_compile_hint_for_long_job(tmp_path, capsys):
    job = _job()
    job.job_id = "long-est"
    job.save(tmp_path / "job.yaml")
    assert cli.main(["estimate", str(tmp_path / "job.yaml"), "--gpu", "b200", "--no-calibration"]) == 0
    out = capsys.readouterr().out
    assert "hint:" in out and "--compile" in out

    short = _job(num_train=32, epochs=1, effective_batch=16)
    short.job_id = "short-est"
    short.save(tmp_path / "short.yaml")
    assert cli.main(["estimate", str(tmp_path / "short.yaml"), "--gpu", "b200", "--no-calibration"]) == 0
    assert "hint:" not in capsys.readouterr().out
