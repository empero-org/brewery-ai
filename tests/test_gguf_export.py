"""P4.5: GGUF export guards + tooling discovery.

The actual convert+quantize needs a local llama.cpp build, so it runs on the machine that has
it (CI/hardware); these tests cover the validation and discovery that don't.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brewery_ai.models.registry import get_model
from brewery_ai.train import export  # type: ignore[attr-defined]
from brewery_ai.train.config import build_job


def _text_run(tmp_path):
    m = get_model("Qwen/Qwen3-8B")
    job, _ = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=100, vram_gb=80.0)
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")
    return run_dir


def test_gguf_quants_listed():
    assert "Q4_K_M" in export.GGUF_QUANTS and "F16" in export.GGUF_QUANTS


def test_export_gguf_rejects_bad_quant(tmp_path):
    run_dir = _text_run(tmp_path)
    with pytest.raises(ValueError):
        export.export_gguf(run_dir, tmp_path / "out.gguf", quant="BOGUS")


def test_find_llama_cpp_discovery(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    monkeypatch.setattr(export.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [Path(llama_cpp_dir)] if llama_cpp_dir else [])
    d = tmp_path / "llama"
    (d / "build" / "bin").mkdir(parents=True)
    (d / "convert_hf_to_gguf.py").write_text("# convert", encoding="utf-8")
    (d / "build" / "bin" / "llama-quantize").write_text("# quant", encoding="utf-8")
    conv, quant = export._find_llama_cpp(d)
    assert conv.name == "convert_hf_to_gguf.py" and quant.name == "llama-quantize"
    with pytest.raises(FileNotFoundError):  # nowhere to find it
        export._find_llama_cpp(tmp_path / "nope")


def test_export_gguf_missing_tooling_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    monkeypatch.setattr(export.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [Path(llama_cpp_dir)] if llama_cpp_dir else [])
    run_dir = _text_run(tmp_path)
    with pytest.raises(FileNotFoundError):  # valid quant, but no llama.cpp -> clear error before merging
        export.export_gguf(run_dir, tmp_path / "out.gguf", quant="Q4_K_M", llama_cpp_dir=str(tmp_path / "no-llama"))


def test_find_llama_cpp_finds_windows_release_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    monkeypatch.setattr(export.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [Path(llama_cpp_dir)] if llama_cpp_dir else [])
    d = tmp_path / "llama"
    rel = d / "build" / "bin" / "Release"
    rel.mkdir(parents=True)
    (d / "convert_hf_to_gguf.py").write_text("# convert", encoding="utf-8")
    (rel / "llama-quantize.exe").write_text("# quant", encoding="utf-8")
    conv, quant = export._find_llama_cpp(d)
    assert conv == d / "convert_hf_to_gguf.py"
    assert quant == rel / "llama-quantize.exe"
    status = export.llama_cpp_status(d)
    assert status["found"] and status["quantize_built"] and status["quantize"] == str(rel / "llama-quantize.exe")


def test_export_gguf_calls_convert_with_outfile_then_quantize(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("LLAMA_CPP", str(tmp_path / "nope"))
    monkeypatch.setattr(export.shutil, "which", lambda *a, **k: None)
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [Path(llama_cpp_dir)] if llama_cpp_dir else [])
    d = tmp_path / "llama"
    rel = d / "build" / "bin" / "Release"
    rel.mkdir(parents=True)
    (d / "convert_hf_to_gguf.py").write_text("# convert", encoding="utf-8")
    (rel / "llama-quantize.exe").write_text("# quant", encoding="utf-8")
    run_dir = _text_run(tmp_path)
    monkeypatch.setattr(export, "export_run", lambda run_dir, out_dir, merge=False, **kw: (Path(out_dir).mkdir(parents=True, exist_ok=True), {"kind": "merged"})[1])
    calls = []

    def fake_run(cmd, check=False, **kw):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        if "convert_hf_to_gguf.py" in cmd[1]:
            assert "--outfile" in cmd  # the converter takes the output path as an option, not positionally
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"f16")
        else:
            Path(cmd[2]).write_bytes(b"q4")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    report = export.export_gguf(run_dir, tmp_path / "out.gguf", quant="Q4_K_M", llama_cpp_dir=str(d), smoke_test=False)
    assert len(calls) == 2
    conv_cmd, quant_cmd = calls
    assert conv_cmd[1] == str(d / "convert_hf_to_gguf.py") and conv_cmd[2] == str(run_dir / "gguf_merge")
    assert conv_cmd[conv_cmd.index("--outfile") + 1] == str(tmp_path / "out.f16.gguf")
    assert quant_cmd[0] == str(rel / "llama-quantize.exe") and quant_cmd[-1] == "Q4_K_M"
    assert report["quant"] == "Q4_K_M" and report["gguf"] == str(tmp_path / "out.gguf")