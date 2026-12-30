"""First-run smoke test: the commands a new user runs right after installing."""

from __future__ import annotations

from types import SimpleNamespace

from brewery_ai import cli
from brewery_ai import settings as settings_mod
from brewery_ai.hardware import kernels as kernels_mod
from brewery_ai.hardware import probe as probe_mod
from brewery_ai.settings import Settings
from brewery_ai.train import export as export_mod


def _stub_environment(monkeypatch):
    monkeypatch.setattr(settings_mod, "load_settings", lambda: Settings())
    monkeypatch.setattr(probe_mod, "probe", lambda with_torch=False: {"gpus": [], "torch": {}, "ram_gb": 16, "disk": {"free_gb": 10}})
    monkeypatch.setattr(probe_mod, "gpu_power_state", lambda: [])
    monkeypatch.setattr(kernels_mod, "kernel_warnings", lambda: [])
    monkeypatch.setattr(export_mod, "llama_cpp_status", lambda llama_cpp_dir=None: {"found": True, "dir": "/opt/llama.cpp", "quantize_built": True})


def test_doctor_works_on_a_fresh_install(monkeypatch, capsys):
    _stub_environment(monkeypatch)
    assert cli._doctor(SimpleNamespace()) == 0
    out = capsys.readouterr().out
    assert "Ready to train" in out
    assert "brewery doctor --fix" in out  # the tip is shown when --fix was not used


def test_models_command_lists_supported_models(monkeypatch, capsys):
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    assert "Supported base models" in out and "Qwen" in out


def test_profiles_list_works_on_a_fresh_install(monkeypatch, capsys):
    assert cli.main(["profiles", "list"]) == 0
    out = capsys.readouterr().out
    assert "qwen_image_edit" in out or "Qwen-Image-Edit" in out


def test_try_this_first_example_is_valid():
    from pathlib import Path

    from brewery_ai.etf.io import read_records

    path = Path(__file__).resolve().parents[1] / "examples" / "try_this_first.jsonl"
    assert len(read_records(path)) == 5
