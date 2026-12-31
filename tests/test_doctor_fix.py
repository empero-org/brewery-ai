"""`brewery doctor --fix`: safe automatic fixes (config dir, Triton cache, llama.cpp clone/build)."""

from __future__ import annotations

import os
from types import SimpleNamespace

from brewery_ai import doctor


def test_python_headers_status_reports_a_missing_header(monkeypatch, tmp_path):
    import sysconfig

    include = tmp_path / "include"
    include.mkdir()
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **kw: {"include": str(include)})
    status = doctor.python_headers_status()
    assert status["found"] is False
    assert "Python.h" in status["reason"]

def test_python_headers_status_reports_a_present_header(monkeypatch, tmp_path):
    import sysconfig

    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("/* header */")
    from brewery_ai import codegen

    major, minor, micro = codegen.interpreter_version()
    (include / "patchlevel.h").write_text(
        f"#define PY_MAJOR_VERSION {major}\n#define PY_MINOR_VERSION {minor}\n#define PY_MICRO_VERSION {micro}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **kw: {"include": str(include)})
    status = doctor.python_headers_status()
    assert status["found"] is True
    assert status["reason"] is None

def test_triton_cache_dir_follows_the_environment(monkeypatch, tmp_path):
    """Triton writes one directory per kernel key *inside* TRITON_CACHE_DIR itself."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-root"))
    assert doctor.triton_cache_dir() == tmp_path / "triton-root"

def test_triton_cache_dir_defaults_under_home(monkeypatch, tmp_path):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Path.home() on Windows
    assert doctor.triton_cache_dir() == tmp_path / ".triton" / "cache"

def test_triton_cache_status_flags_a_missing_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "nope"))
    status = doctor.triton_cache_status()
    assert status["exists"] is False
    assert status["writable"] is False

def test_triton_cache_status_flags_a_writable_directory(monkeypatch, tmp_path):
    root = tmp_path / "root"
    cache = root / "cache"
    cache.mkdir(parents=True)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(root))
    status = doctor.triton_cache_status()
    assert status["exists"] is True and status["writable"] is True

def test_triton_cache_status_flags_a_root_owned_cache(monkeypatch, tmp_path):
    """The real failure on this machine: ~/.triton is writable, its cache/ is not."""
    cache = tmp_path / ".triton" / "cache"
    cache.mkdir(parents=True)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Path.home() on Windows
    monkeypatch.setattr(os, "access", lambda path, mode: not str(path).endswith("cache"))
    status = doctor.triton_cache_status()
    assert status["exists"] is True
    assert status["writable"] is False
    assert "not writable" in status["reason"]

def test_fix_triton_cache_dir_creates_it(monkeypatch, tmp_path):
    root = tmp_path / "root"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(root))
    msg = doctor.fix_triton_cache_dir()
    # Triton writes one directory per kernel key inside TRITON_CACHE_DIR itself
    assert root.is_dir()
    assert msg and "created the Triton cache" in msg
    assert doctor.fix_triton_cache_dir() is None  # already there: no-op

def test_fix_triton_cache_dir_redirects_an_unwritable_directory(monkeypatch, tmp_path):
    """Changing permissions is not a safe automatic fix, so it redirects instead.

    It used to return None, which made `doctor --fix` look like it had worked while
    the cache was still unusable.
    """
    cache = tmp_path / ".triton" / "cache"
    cache.mkdir(parents=True)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Path.home() on Windows
    monkeypatch.setenv("BREWERY_AI_HOME", str(tmp_path / "config"))
    real_access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode: False if str(path) == str(cache) else real_access(path, mode))

    msg = doctor.fix_triton_cache_dir()
    assert msg, "the read-only cache must be reported"
    assert "not writable" in msg
    fallback = tmp_path / "config" / "triton-cache"
    assert fallback.is_dir(), "a writable cache must be prepared"

def test_fix_config_dir_creates_missing(tmp_path, monkeypatch):
    target = tmp_path / "config"
    monkeypatch.setenv("BREWERY_AI_HOME", str(target))
    msg = doctor.fix_config_dir()
    assert target.is_dir() and msg and "created config directory" in msg
    assert doctor.fix_config_dir() is None  # already there: no-op


def test_fix_llama_cpp_clones_when_missing(tmp_path):
    dest = tmp_path / "llama.cpp"
    calls: list[list[str]] = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    states = [
        {"found": False},
        {"found": True, "dir": str(dest), "quantize_built": True},
    ]

    def status_fn():
        return states.pop(0)

    msgs = doctor.fix_llama_cpp(runner=runner, which=lambda name: "/usr/bin/" + name, target=dest, status_fn=status_fn)
    assert any("cloned llama.cpp" in m for m in msgs)
    assert calls and calls[0][:3] == ["git", "clone", "--depth"]


def test_fix_llama_cpp_builds_quantize(tmp_path):
    root = tmp_path / "llama.cpp"
    root.mkdir()
    calls: list[list[str]] = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    msgs = doctor.fix_llama_cpp(
        runner=runner,
        which=lambda name: "/usr/bin/" + name,
        status_fn=lambda: {"found": True, "dir": str(root), "quantize_built": False},
    )
    assert any("built llama-quantize" in m for m in msgs)
    assert any(c[:2] == ["cmake", "-S"] for c in calls)
    assert any("--target" in c and "llama-quantize" in c for c in calls)


def test_fix_llama_cpp_reports_missing_git():
    msgs = doctor.fix_llama_cpp(
        runner=lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
        which=lambda name: None,
        status_fn=lambda: {"found": False},
    )
    assert msgs and "git is not installed" in msgs[0]


def test_doctor_fix_flag_runs_fixes(monkeypatch, capsys):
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
    monkeypatch.setattr(export_mod, "llama_cpp_status", lambda llama_cpp_dir=None: {"found": True, "dir": "/opt/llama.cpp", "quantize_built": True})
    monkeypatch.setattr(doctor, "fix_environment", lambda **kw: ["created config directory /tmp/cfg"])
    assert cli._doctor(SimpleNamespace(fix=True)) == 0
    out = capsys.readouterr().out
    assert "created config directory" in out and "Ready to train" in out


def test_llama_cpp_fetches_and_checks_out_a_pinned_revision(tmp_path):
    target = tmp_path / "llama.cpp"
    calls = []
    statuses = iter([
        {"found": False},
        {"found": True, "dir": str(target), "quantize_built": True},
    ])

    def runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    messages = doctor.fix_llama_cpp(
        runner=runner, which=lambda _name: "/usr/bin/git", target=target, status_fn=lambda: next(statuses),
    )
    assert any(cmd[:2] == ["git", "-C"] and "fetch" in cmd and doctor.LLAMA_CPP_REVISION in cmd for cmd, _kw in calls)
    assert any("checkout" in cmd and doctor.LLAMA_CPP_REVISION in cmd for cmd, _kw in calls)
    assert all(kwargs["timeout"] == doctor.DOCTOR_COMMAND_TIMEOUT_SECONDS for _cmd, kwargs in calls)
    assert doctor.LLAMA_CPP_REVISION in messages[0]


def test_llama_cpp_accepts_an_existing_pinned_checkout(tmp_path):
    root = tmp_path / "llama.cpp"
    root.mkdir()
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        if "rev-parse" in cmd:
            return SimpleNamespace(returncode=0, stdout=doctor.LLAMA_CPP_REVISION + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    messages = doctor.fix_llama_cpp(
        runner=runner, which=lambda _name: "/usr/bin/git",
        status_fn=lambda: {"found": True, "dir": str(root), "quantize_built": True},
    )
    assert messages == []
    assert not any("fetch" in cmd for cmd in calls)
    assert not any(cmd[:2] == ["cmake", "-S"] for cmd in calls)


def test_llama_cpp_checks_out_the_pin_when_an_existing_checkout_differs(tmp_path):
    root = tmp_path / "llama.cpp"
    root.mkdir()
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        if "rev-parse" in cmd:
            return SimpleNamespace(returncode=0, stdout="old-revision\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    messages = doctor.fix_llama_cpp(
        runner=runner, which=lambda _name: "/usr/bin/git",
        status_fn=lambda: {"found": True, "dir": str(root), "quantize_built": True},
    )
    assert any("fetch" in cmd and doctor.LLAMA_CPP_REVISION in cmd for cmd in calls)
    assert any("checkout" in cmd and doctor.LLAMA_CPP_REVISION in cmd for cmd in calls)
    assert any(cmd[:2] == ["cmake", "-S"] for cmd in calls)
    assert any("built llama-quantize" in message for message in messages)


def test_llama_cpp_refuses_to_build_an_unverifiable_existing_checkout(tmp_path):
    root = tmp_path / "llama.cpp"
    root.mkdir()

    def runner(cmd, **kwargs):
        if "rev-parse" in cmd:
            return SimpleNamespace(returncode=128, stdout="", stderr="not a git repository")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    messages = doctor.fix_llama_cpp(
        runner=runner, which=lambda _name: "/usr/bin/git",
        status_fn=lambda: {"found": True, "dir": str(root), "quantize_built": False},
    )
    assert messages and "could not verify" in messages[0]
