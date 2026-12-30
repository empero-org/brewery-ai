"""P3.3: reward-model exports bundle the scalar value head alongside the adapter."""

from __future__ import annotations

import json

from brewery_ai.models.registry import get_model
from brewery_ai.train import export  # type: ignore[attr-defined]
from brewery_ai.train.config import build_job


def test_rm_export_bundles_value_head(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "copy_license_files", lambda *a, **k: [])  # no network
    m = get_model("Qwen/Qwen3-8B")
    job, rep = build_job(model=m, project="t", method="lora", objective="rm", train_path="data/train.jsonl", eval_path=None, num_train=100, vram_gb=80.0)
    assert not rep["errors"]
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")
    (run_dir / "final" / "value_head.pt").write_bytes(b"head")

    result = export.export_run(run_dir, tmp_path / "out")
    assert "value_head.pt" in result["files"]
    summary = json.loads((tmp_path / "out" / "brewery.json").read_text())
    assert summary["objective"] == "rm"


def test_non_rm_export_has_no_head(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "copy_license_files", lambda *a, **k: [])
    m = get_model("Qwen/Qwen3-8B")
    job, _ = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=100, vram_gb=80.0)
    run_dir = tmp_path / "run2"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")
    (run_dir / "final" / "value_head.pt").write_bytes(b"should-not-be-copied")
    result = export.export_run(run_dir, tmp_path / "out2")
    assert "value_head.pt" not in result["files"]  # only RM exports bundle the head