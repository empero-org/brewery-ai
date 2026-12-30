"""GGUF preflight: llama.cpp auto-discovery, the install hint and the doctor line."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from brewery_ai.train import export  # type: ignore[attr-defined]


def _fake_checkout(path, *, quantize=False):
    path.mkdir(parents=True, exist_ok=True)
    (path / "convert_hf_to_gguf.py").write_text("# convert" + chr(10), encoding="utf-8")
    if quantize:
        (path / "build" / "bin").mkdir(parents=True)
        (path / "build" / "bin" / "llama-quantize").write_text("", encoding="utf-8")
    return path


def test_explicit_dir_and_env_var_win(tmp_path, monkeypatch):
    explicit = _fake_checkout(tmp_path / "explicit", quantize=True)
    env_dir = _fake_checkout(tmp_path / "from_env")
    monkeypatch.setenv("LLAMA_CPP", str(env_dir))
    conv, quant = export._find_llama_cpp(explicit)
    assert conv == explicit / "convert_hf_to_gguf.py"
    assert quant == explicit / "build" / "bin" / "llama-quantize"
    conv, quant = export._find_llama_cpp()
    assert conv == env_dir / "convert_hf_to_gguf.py"
    assert quant == env_dir / "llama-quantize"


def test_common_locations_are_searched(tmp_path, monkeypatch):
    home = tmp_path / "home"
    checkout = _fake_checkout(home / "llama.cpp")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    assert (home / "llama.cpp") in export._llama_cpp_candidates()
    conv, quant = export._find_llama_cpp()
    assert conv == checkout / "convert_hf_to_gguf.py"
    assert quant == checkout / "llama-quantize"


def test_path_lookup_accepts_convert_or_quantize(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    _fake_checkout(bin_dir)
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [])
    monkeypatch.setattr(export.shutil, "which", lambda name: str(bin_dir / name) if name == "convert_hf_to_gguf.py" else None)
    conv, quant = export._find_llama_cpp()
    assert conv == bin_dir / "convert_hf_to_gguf.py" and quant == bin_dir / "llama-quantize"
    monkeypatch.setattr(export.shutil, "which", lambda name: str(bin_dir / name) if name == "llama-quantize" else None)
    conv, quant = export._find_llama_cpp()
    assert conv == bin_dir / "convert_hf_to_gguf.py" and quant == bin_dir / "llama-quantize"


def test_missing_checkout_raises_with_install_hints(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [tmp_path / "nope"])
    with pytest.raises(FileNotFoundError) as err:
        export._find_llama_cpp()
    text = str(err.value)
    assert "git clone https://github.com/ggml-org/llama.cpp" in text
    assert "LLAMA_CPP" in text and "llama-quantize" in text


def test_llama_cpp_status_reports_found_and_built(tmp_path, monkeypatch):
    checkout = _fake_checkout(tmp_path / "llama.cpp")
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [checkout])
    monkeypatch.setattr(export.shutil, "which", lambda name: None)
    status = export.llama_cpp_status()
    assert status["found"] is True and status["dir"] == str(checkout) and status["quantize_built"] is False
    _fake_checkout(checkout, quantize=True)
    assert export.llama_cpp_status()["quantize_built"] is True
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [tmp_path / "nope"])
    missing = export.llama_cpp_status()
    assert missing["found"] is False and "git clone" in missing["error"]


def test_doctor_reports_llama_cpp(monkeypatch, capsys):
    from brewery_ai import cli
    from brewery_ai import settings as settings_mod
    from brewery_ai.hardware import kernels as kernels_mod
    from brewery_ai.hardware import probe as probe_mod
    from brewery_ai.settings import Settings
    from brewery_ai.train import export as export_mod

    monkeypatch.setattr(settings_mod, "load_settings", lambda: Settings())
    monkeypatch.setattr(probe_mod, "probe", lambda with_torch=False: {"gpus": [], "torch": {}, "ram_gb": 16, "disk": {"free_gb": 10}})
    monkeypatch.setattr(probe_mod, "gpu_power_state", lambda: [])
    monkeypatch.setattr(kernels_mod, "kernel_warnings", lambda: [])
    monkeypatch.setattr(export_mod, "llama_cpp_status", lambda llama_cpp_dir=None: {"found": False, "error": "nope"})
    assert cli._doctor(SimpleNamespace()) == 0
    out = capsys.readouterr().out
    assert "llama.cpp not found" in out and "LOCALAPPDATA" in out and "Program Files" in out
    monkeypatch.setattr(export_mod, "llama_cpp_status", lambda llama_cpp_dir=None: {"found": True, "dir": "/opt/llama.cpp", "quantize_built": True})
    assert cli._doctor(SimpleNamespace()) == 0
    assert "llama.cpp: /opt/llama.cpp" in capsys.readouterr().out


def test_windows_install_dirs_are_searched(tmp_path, monkeypatch):
    local = tmp_path / "LocalAppData"
    program = tmp_path / "Program Files"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setenv("ProgramFiles", str(program))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "Program Files (x86)"))
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    cands = export._llama_cpp_candidates()
    assert local / "Programs" / "llama.cpp" in cands
    assert program / "llama.cpp" in cands
    assert (tmp_path / "Program Files (x86)") / "llama.cpp" in cands


@pytest.mark.skipif(os.name != 'nt', reason='simulates Windows .exe lookup by patching os.name')
def test_path_lookup_accepts_exe_variant(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    _fake_checkout(bin_dir)
    (bin_dir / "llama-quantize.exe").write_text("", encoding="utf-8")
    monkeypatch.delenv("LLAMA_CPP", raising=False)
    monkeypatch.setattr(export, "_llama_cpp_candidates", lambda llama_cpp_dir=None: [])
    monkeypatch.setattr(export.os, "name", "nt")
    monkeypatch.setattr(export.shutil, "which", lambda name: str(bin_dir / name) if name in ("convert_hf_to_gguf.py", "llama-quantize.exe") else None)
    conv, quant = export._find_llama_cpp()
    assert conv == bin_dir / "convert_hf_to_gguf.py"
    assert quant == bin_dir / "llama-quantize.exe"
