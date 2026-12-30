"""Regression tests for transactional exports and safe publication."""

from __future__ import annotations

import json

import pytest

from brewery_ai.models.registry import get_model
from brewery_ai.train import export
from brewery_ai.train.config import build_job


def _run(tmp_path, *, model_id="Qwen/Qwen3-0.6B", method="lora", image=False):
    info = get_model(model_id)
    kwargs = {"overrides": {"trigger_word": "sks"}} if image else None
    job, _ = build_job(
        model=info,
        project="t",
        method=method,
        train_path="data/train.jsonl",
        eval_path=None,
        num_train=12,
        vram_gb=96 if image else 80,
        overrides=kwargs,
    )
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")
    return run_dir


def _no_license_download(monkeypatch):
    monkeypatch.setattr(export, "copy_license_files", lambda *args, **kwargs: [])


def test_failed_license_export_preserves_the_previous_output(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, model_id="meta-llama/Llama-3.2-1B-Instruct")
    out = tmp_path / "out"
    out.mkdir()
    (out / "sentinel.txt").write_text("keep me")

    def missing_files(model_id, names, out_dir, missing=None):
        if missing is not None:
            missing.extend(names)
        return []

    monkeypatch.setattr(export, "copy_license_files", missing_files)
    with pytest.raises(ValueError, match="required licence"):
        export.export_run(run_dir, out)
    assert (out / "sentinel.txt").read_text() == "keep me"
    assert not list(tmp_path.glob(".out.tmp-*"))


def test_invalid_results_are_rejected_before_replacing_output(tmp_path):
    run_dir = _run(tmp_path)
    (run_dir / "results.json").write_text("{not json")
    out = tmp_path / "out"
    out.mkdir()
    (out / "sentinel.txt").write_text("keep me")
    with pytest.raises(ValueError, match="could not read"):
        export.export_run(run_dir, out)
    assert (out / "sentinel.txt").read_text() == "keep me"


def test_export_cannot_replace_its_source_run(tmp_path):
    run_dir = _run(tmp_path)
    source = run_dir / "final" / "adapter_config.json"
    source.write_text("{}")
    with pytest.raises(ValueError, match="replace the run"):
        export.export_run(run_dir, run_dir)
    assert source.read_text() == "{}"
    assert (run_dir / "job.yaml").is_file()


def test_full_export_excludes_resume_and_optimizer_state(tmp_path, monkeypatch):
    _no_license_download(monkeypatch)
    run_dir = _run(tmp_path, method="full")
    final = run_dir / "final"
    allowed = {
        "config.json": "config",
        "model.safetensors": "weights",
        "model-00001-of-00002.safetensors": "shard",
    }
    for name, payload in allowed.items():
        (final / name).write_text(payload)
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin", "notes.txt"):
        (final / name).write_text("secret")
    export.export_run(run_dir, tmp_path / "out")
    out = tmp_path / "out"
    assert all((out / name).read_text() == payload for name, payload in allowed.items())
    assert not any((out / name).exists() for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin", "notes.txt"))
    summary = json.loads((out / "brewery.json").read_text())
    assert summary["export"] == "full"


def test_image_lora_export_uses_an_allowlist(tmp_path, monkeypatch):
    _no_license_download(monkeypatch)
    run_dir = _run(tmp_path, model_id="Qwen/Qwen-Image-2.1", image=True)
    final = run_dir / "final"
    (final / "pytorch_lora_weights.safetensors").write_text("weights")
    (final / "optimizer.pt").write_text("secret")
    (final / "trainer_state.json").write_text("secret")
    export.export_run(run_dir, tmp_path / "out")
    out = tmp_path / "out"
    assert (out / "pytorch_lora_weights.safetensors").read_text() == "weights"
    assert not (out / "optimizer.pt").exists()
    assert not (out / "trainer_state.json").exists()
