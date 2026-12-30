"""Adapter audit before merge/export."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from brewery_ai.models.registry import get_model
from brewery_ai.train import export
from brewery_ai.train.config import build_job


def _adapter(path, *, base="Qwen/Qwen3-0.6B", weights=None):
    adapter = path
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}), encoding="utf-8")
    save_file(weights if weights is not None else {"lora_A": torch.ones(2, 2)}, str(adapter / "adapter_model.safetensors"))
    return adapter


def test_audit_adapter_accepts_matching_base_and_nonzero_delta(tmp_path):
    audit = export.audit_adapter(_adapter(tmp_path / "a"), expected_base="Qwen/Qwen3-0.6B")
    assert audit["accepted"] is True
    assert audit["base_model_match"] is True
    assert audit["tensor_count"] == 1 and audit["delta_norm"] > 0


def test_audit_adapter_rejects_base_mismatch_and_trivial_delta(tmp_path):
    mismatch = export.audit_adapter(_adapter(tmp_path / "a", base="other/model"), expected_base="Qwen/Qwen3-0.6B")
    assert mismatch["accepted"] is False and any("declares base" in e for e in mismatch["errors"])
    trivial = export.audit_adapter(_adapter(tmp_path / "b", weights={"lora_A": torch.zeros(2, 2)}), expected_base="Qwen/Qwen3-0.6B")
    assert trivial["accepted"] is False and any("delta norm" in e for e in trivial["errors"])


def _run(tmp_path):
    info = get_model("Qwen/Qwen3-0.6B")
    job, report = build_job(
        model=info, project="t", method="lora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=12, vram_gb=80,
    )
    assert not report["errors"], report
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")
    return run_dir


def test_export_records_adapter_audit_in_report_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "copy_license_files", lambda *args, **kwargs: [])
    run_dir = _run(tmp_path)
    _adapter(run_dir / "final")
    report = export.export_run(run_dir, tmp_path / "out")
    assert report["adapter_audit"]["accepted"] is True
    summary = json.loads((tmp_path / "out" / "brewery.json").read_text(encoding="utf-8"))
    assert summary["adapter_audit"]["accepted"] is True
    assert (run_dir / "adapter_audit.json").is_file()


def test_merge_export_fails_on_adapter_audit_error(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "copy_license_files", lambda *args, **kwargs: [])
    monkeypatch.setattr(export, "audit_adapter", lambda *args, **kwargs: {"accepted": False, "errors": ["bad base"]})
    run_dir = _run(tmp_path)
    (run_dir / "final" / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="adapter audit failed"):
        export.export_run(run_dir, tmp_path / "out", merge=True)
    assert not (tmp_path / "out").exists()
