"""Lightweight pre-training preview manifests and runner configuration."""

from __future__ import annotations

import json
from types import SimpleNamespace

from brewery_ai.models.registry import get_model
from brewery_ai.train.checkpoint import get_checkpoint_history, get_current_version, latest_checkpoint
from brewery_ai.train.config import build_job
from brewery_ai.train.preview import run_preview


def _job(tmp_path, **overrides):
    model = get_model("Qwen/Qwen3-0.6B")
    job, report = build_job(
        model=model, project="t", method="lora", objective="sft",
        train_path=str(tmp_path / "train.jsonl"), eval_path=None,
        num_train=100, vram_gb=12, bf16=True, overrides=overrides,
    )
    assert not report["errors"], report
    return job


def test_preview_writes_manifest_and_ledger_without_checkpoint_weights(tmp_path):
    job = _job(tmp_path, preview=True)
    run_dir = tmp_path / "run"
    status = SimpleNamespace(set=lambda **kw: None)
    manifest = run_preview(job, run_dir, status)
    assert manifest["stage"] == "preview"
    assert manifest["version_id"] == "qwen3:Qwen/Qwen3-0.6B@0.0.1"
    assert manifest["planned_steps"] > 0
    previews = list((run_dir / "previews").glob("preview-*.json"))
    assert len(previews) == 1
    assert json.loads(previews[0].read_text(encoding="utf-8"))["version_id"] == manifest["version_id"]
    history = get_checkpoint_history(run_dir)
    assert history[0]["status"] == "preview" and history[0]["checkpoint"].startswith("previews/")
    assert get_current_version(run_dir) is None
    assert latest_checkpoint(run_dir) is None
    assert not (run_dir / "checkpoints" / "checkpoint-0").exists()


def test_preview_does_not_load_the_model(tmp_path, monkeypatch):
    job = _job(tmp_path)
    monkeypatch.setattr(type(job), "resolved_model", lambda self: (_ for _ in ()).throw(AssertionError("model loaded")))
    manifest = run_preview(job, tmp_path / "run")
    assert manifest["base_model"] == job.base_model


def test_preview_skips_on_resume(tmp_path):
    job = _job(tmp_path)
    run_dir = tmp_path / "run"
    assert run_preview(job, run_dir, resume=True) == {"skipped": True, "reason": "resume"}
    assert not (run_dir / "previews").exists()


def test_preview_failure_cleans_partial_manifest(tmp_path, monkeypatch):
    job = _job(tmp_path)
    run_dir = tmp_path / "run"

    def fail(*args, **kwargs):
        raise RuntimeError("ledger failed")

    monkeypatch.setattr("brewery_ai.train.preview.add_checkpoint_entry", fail)
    try:
        run_preview(job, run_dir)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected preview failure")
    assert not list((run_dir / "previews").glob("preview-*.json"))


def test_preview_flag_round_trips_through_build_job(tmp_path):
    assert _job(tmp_path).runtime.preview is False
    assert _job(tmp_path, preview=True).runtime.preview is True


def test_runner_records_preview_before_dispatch(tmp_path, monkeypatch):
    from brewery_ai.train import runner

    job = _job(tmp_path, preview=True)
    run_dir = tmp_path / "run"
    job.save(run_dir / "job.yaml")
    monkeypatch.setattr(runner, "prepare_codegen_environment", lambda: {})
    monkeypatch.setattr(runner, "validate_job", lambda job, info: ([], []))
    monkeypatch.setattr(runner, "missing_profile_packages", lambda info: [])
    monkeypatch.setattr(runner, "compile_hint_for_job", lambda job: "")
    monkeypatch.setattr(runner, "_uses_mlx", lambda job: False)
    monkeypatch.setattr(runner, "run_text", lambda job, run_dir, status, resume: {"metrics": {}, "stopped": False})
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    assert runner.run(run_dir / "job.yaml") == 0
    assert list((run_dir / "previews").glob("preview-*.json"))
    assert get_checkpoint_history(run_dir)[0]["status"] == "preview"
