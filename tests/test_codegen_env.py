"""Triton codegen needs two things that are easy to be missing: ``Python.h`` and a
writable kernel cache.

Without the headers, the first Triton kernel fails with an opaque C error::

    triton/backends/nvidia/driver.c:9:10: fatal error: Python.h: No such file or directory

Without a writable cache (``~/.triton/cache`` is often root-owned), it fails with
a permission error instead. Both are silent until a kernel is launched, which is
why they are checked up front by ``brewery doctor``.

The tests here never touch the network: the download path is exercised with a
fake ``apt download`` that produces a local .deb-like archive.
"""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from brewery_ai import codegen

# -- finding the headers ------------------------------------------------------

def test_the_system_headers_are_found_when_they_are_there(monkeypatch, tmp_path):
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("#define PY_VERSION \"3.12.3\"\n")
    (include / "patchlevel.h").write_text('#define PY_VERSION "3.12.3"\n')
    monkeypatch.setattr(codegen, "system_include_dir", lambda: include)
    monkeypatch.setattr(codegen, "vendored_include_dir", lambda: None)

    assert codegen.python_include_dir() == include


def test_a_vendored_copy_counts_as_found(monkeypatch, tmp_path):
    include = tmp_path / "vendored"
    include.mkdir()
    (include / "Python.h").write_text("")
    (include / "patchlevel.h").write_text('#define PY_VERSION "3.12.3"\n')
    monkeypatch.setattr(codegen, "system_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "vendored_include_dir", lambda: include)

    assert codegen.python_include_dir() == include


def test_headers_from_another_patch_release_are_refused(monkeypatch, tmp_path):
    """A Python.h from a different patch release disagrees about the ABI."""
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    (include / "patchlevel.h").write_text('#define PY_VERSION "3.11.9"\n')

    monkeypatch.setattr(codegen, "_has_header", lambda p: True)
    monkeypatch.setattr(codegen, "_header_version", lambda p: (3, 11, 9))
    monkeypatch.setattr(codegen, "interpreter_version", lambda: (3, 12, 3))

    assert codegen.system_include_dir() is None


def test_the_interpreter_version_is_read_from_the_running_python():
    major, minor, micro = codegen.interpreter_version()
    assert (major, minor) == sys.version_info[:2]
    assert micro == sys.version_info[2]


# -- the download path --------------------------------------------------------

def test_the_headers_are_fetched_without_root(monkeypatch, tmp_path):
    """`apt download` needs neither root nor a password; the .deb is unpacked."""
    calls: list[list[str]] = []
    major, minor, micro = codegen.interpreter_version()

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        if cmd[:2] == ["apt", "download"]:
            # pretend the .deb landed in the working directory
            work = Path(kw["cwd"])
            (work / "fake.deb").write_bytes(b"")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["dpkg-deb", "-x"]:
            target = Path(cmd[3])
            dest = target / "include" / f"python{major}.{minor}"
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "Python.h").write_text("")
            (dest / "patchlevel.h").write_text(f'#define PY_VERSION "{major}.{minor}.{micro}"\n')
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "vendor")
    monkeypatch.setattr(codegen, "system_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "cpath_include_dir", lambda *args: None)
    monkeypatch.setattr(codegen, "subprocess", type("S", (), {"run": staticmethod(fake_run)}))

    found, message = codegen.ensure_python_headers(allow_download=True)
    assert found is not None, message
    assert (found / "Python.h").exists()
    assert any(c[:2] == ["apt", "download"] for c in calls), calls
    assert any(c[:2] == ["dpkg-deb", "-x"] for c in calls), calls


def test_a_failed_download_is_remembered(monkeypatch, tmp_path):
    """A machine without the package must not retry on every training run."""
    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "vendor")
    monkeypatch.setattr(codegen, "python_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "_download_headers", lambda dest: (False, "apt is not installed"))

    found, message = codegen.ensure_python_headers(allow_download=True)
    assert found is None
    assert "apt is not installed" in message

    # the second call does not try again
    monkeypatch.setattr(codegen, "_download_headers", lambda dest: pytest.fail("the download must not be retried"))
    found2, message2 = codegen.ensure_python_headers(allow_download=True)
    assert found2 is None
    assert "apt is not installed" in message2


# -- the cache ----------------------------------------------------------------

def test_a_writable_cache_is_left_alone(monkeypatch, tmp_path):
    """Triton writes one directory per kernel key inside TRITON_CACHE_DIR itself."""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))

    path, message = codegen.ensure_triton_cache()
    assert path == cache
    assert "writable" in message


def test_a_read_only_cache_is_replaced(monkeypatch, tmp_path):
    """`~/.triton/cache` is often root-owned: a per-user cache is used instead."""
    cache = tmp_path / "rootowned"
    cache.mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(codegen, "triton_cache_dir", lambda: cache)
    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "config")
    # only the root-owned directory is unwritable - the fallback we create is ours
    real_access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: False if str(p) == str(cache) else real_access(p, mode))

    path, message = codegen.ensure_triton_cache()
    assert path is not None
    assert path != cache
    assert path.is_dir()


def test_the_environment_points_at_the_fallback_cache(monkeypatch, tmp_path):
    cache = tmp_path / "rootowned"
    cache.mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(codegen, "triton_cache_dir", lambda: cache)
    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "config")
    real_access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: False if str(p) == str(cache) else real_access(p, mode))

    env = codegen.prepare_codegen_env({})
    assert "TRITON_CACHE_DIR" in env
    assert env["TRITON_CACHE_DIR"] != str(tmp_path)
    assert Path(env["TRITON_CACHE_DIR"]).is_dir()


# -- the environment ----------------------------------------------------------

def test_the_environment_carries_the_headers(monkeypatch, tmp_path):
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    monkeypatch.setattr(codegen, "python_include_dir", lambda: include)
    monkeypatch.setattr(codegen, "system_include_dir", lambda: include)

    env = codegen.prepare_codegen_env({})
    assert include.as_posix() in env.get("CPATH", "")


def test_a_machine_that_needs_nothing_gets_nothing(monkeypatch, tmp_path):
    """The common case must not change the environment at all."""
    cache = tmp_path / "cache"
    cache.mkdir()
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    monkeypatch.setattr(codegen, "python_include_dir", lambda: include)
    monkeypatch.setattr(codegen, "system_include_dir", lambda: include)
    monkeypatch.setattr(codegen, "triton_cache_dir", lambda: cache)
    # the headers are in the place the interpreter expects, so no CPATH is needed
    monkeypatch.setattr(codegen.sysconfig, "get_paths", lambda: {"include": str(include)})

    env = codegen.prepare_codegen_env({"PATH": "/usr/bin"})
    assert env["PATH"] == "/usr/bin"
    assert "CPATH" not in env
    assert "TRITON_CACHE_DIR" not in env


def test_an_existing_cpath_is_kept(monkeypatch, tmp_path):
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    monkeypatch.setattr(codegen, "python_include_dir", lambda: include)
    monkeypatch.setattr(codegen, "system_include_dir", lambda: include)
    monkeypatch.setattr(codegen, "triton_cache_dir", lambda: tmp_path)

    env = codegen.prepare_codegen_env({"CPATH": "/somewhere/else"})
    assert "/somewhere/else" in env["CPATH"]
    assert include.as_posix() in env["CPATH"]


# -- the doctor ---------------------------------------------------------------

def test_the_doctor_reports_the_headers_as_missing_when_they_are(monkeypatch):
    from brewery_ai import doctor

    monkeypatch.setattr(codegen, "python_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "system_include_dir", lambda: None)
    status = doctor.python_headers_status()
    assert status["found"] is False
    assert "Python.h" in status["reason"]


def test_the_doctor_reports_a_vendored_copy_as_found(monkeypatch, tmp_path):
    from brewery_ai import doctor

    monkeypatch.setattr(codegen, "python_include_dir", lambda: tmp_path)
    status = doctor.python_headers_status()
    assert status["found"] is True
    assert status["path"] == str(tmp_path)


def test_doctor_fix_fetches_the_headers(monkeypatch, tmp_path):
    from brewery_ai import doctor

    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "vendor")
    monkeypatch.setattr(codegen, "python_include_dir", lambda: None)
    monkeypatch.setattr(
        codegen, "ensure_python_headers",
        lambda allow_download=True: (tmp_path / "include", "downloaded"),
    )
    message = doctor.fix_python_headers()
    assert message and "Python headers" in message


def test_doctor_fix_says_so_when_it_cannot_fetch_the_headers(monkeypatch, tmp_path):
    from brewery_ai import doctor

    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "vendor")
    monkeypatch.setattr(codegen, "python_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "ensure_python_headers", lambda allow_download=True: (None, "no network"))
    message = doctor.fix_python_headers()
    assert message and "no network" in message


def test_doctor_fix_reports_a_read_only_cache_instead_of_saying_nothing(monkeypatch, tmp_path):
    """It used to return None, so `doctor --fix` looked like it had worked."""
    from brewery_ai import doctor

    cache = tmp_path / "rootowned"
    cache.mkdir()
    monkeypatch.setattr(codegen, "triton_cache_dir", lambda: cache)
    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "config")
    monkeypatch.setattr(os, "access", lambda p, mode: False)

    message = doctor.fix_triton_cache_dir()
    assert message, "the read-only cache must be reported"
    assert "not writable" in message


def test_headers_already_on_cpath_are_used_instead_of_downloading(monkeypatch, tmp_path):
    """The environment may already carry the headers; a second copy would be waste."""
    major, minor, micro = codegen.interpreter_version()
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    (include / "patchlevel.h").write_text(f'#define PY_VERSION "{major}.{minor}.{micro}"\n')
    monkeypatch.setenv("CPATH", str(include))
    monkeypatch.setattr(codegen, "system_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "vendored_include_dir", lambda: None)

    assert codegen.cpath_include_dir() == include
    assert codegen.python_include_dir() == include


def test_no_download_when_cpath_already_has_the_headers(monkeypatch, tmp_path):
    major, minor, micro = codegen.interpreter_version()
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    (include / "patchlevel.h").write_text(f'#define PY_VERSION "{major}.{minor}.{micro}"\n')
    monkeypatch.setenv("CPATH", str(include))
    monkeypatch.setattr(codegen, "system_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "vendored_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "_download_headers", lambda dest: pytest.fail("must not download"))

    found, message = codegen.ensure_python_headers(allow_download=True)
    assert found == include, message


def test_the_multiarch_directory_joins_the_include_path(monkeypatch, tmp_path):
    """`Python.h` includes `<multiarch>/python3.x/pyconfig.h` by name."""
    major, minor, _micro = codegen.interpreter_version()
    include = tmp_path / "usr" / "include" / f"python{major}.{minor}"
    include.mkdir(parents=True)
    (include / "Python.h").write_text("")
    arch = tmp_path / "usr" / "include" / "aarch64-linux-gnu" / f"python{major}.{minor}"
    arch.mkdir(parents=True)
    (arch / "pyconfig.h").write_text("")

    paths = codegen._include_paths_for(include)
    assert include in paths
    assert arch in paths, "the directory containing pyconfig.h must be on the path"
    assert tmp_path / "usr" / "include" in paths, "the multiarch directory must be on the path"


def test_the_worker_prepares_its_own_environment(monkeypatch):
    """The worker may be on another machine, so it cannot rely on the launcher."""
    import inspect

    from brewery_ai.train import runner

    src = inspect.getsource(runner.run)
    assert "prepare_codegen_environment" in src


def test_an_unknown_patch_version_is_not_a_valid_header(monkeypatch, tmp_path):
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **kw: {"include": str(include)})
    assert codegen.system_include_dir() is None


def test_prepare_env_uses_the_supplied_cpath_and_cache(monkeypatch, tmp_path):
    version = codegen.interpreter_version()
    include = tmp_path / "base-include"
    include.mkdir()
    (include / "Python.h").write_text("")
    (include / "patchlevel.h").write_text(f'#define PY_VERSION "{version[0]}.{version[1]}.{version[2]}"')
    other = tmp_path / "other-include"
    other.mkdir()
    (other / "Python.h").write_text("")
    (other / "patchlevel.h").write_text(f'#define PY_VERSION "{version[0]}.{version[1]}.{version[2]}"')
    cache = tmp_path / "base-cache"
    cache.mkdir()
    monkeypatch.setattr(codegen, "system_include_dir", lambda: None)
    monkeypatch.setattr(codegen, "vendor_dir", lambda: tmp_path / "no-vendor")
    monkeypatch.setenv("CPATH", str(other))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "other-cache"))
    env = codegen.prepare_codegen_env({"CPATH": str(include), "TRITON_CACHE_DIR": str(cache)})
    assert str(include) in env["CPATH"]
    assert str(other) not in env["CPATH"]
    assert env["TRITON_CACHE_DIR"] == str(cache)


def test_expired_failure_marker_is_retried(monkeypatch, tmp_path):
    import json
    import time

    vendor = tmp_path / "vendor"
    vendor.mkdir()
    marker = codegen._failure_marker(vendor)
    marker.write_text(json.dumps({"time": time.time() - codegen.FAILED_DOWNLOAD_TTL_SECONDS - 1, "message": "old"}))
    monkeypatch.setattr(codegen, "vendor_dir", lambda: vendor)
    monkeypatch.setattr(codegen, "python_include_dir", lambda *args: None)
    calls = []

    def fail_download(dest):
        calls.append(dest)
        return False, "retry now"

    monkeypatch.setattr(codegen, "_download_headers", fail_download)
    found, message = codegen.ensure_python_headers()
    assert found is None and message == "retry now"
    assert calls == [vendor]


def test_download_rejects_a_different_patch_version(monkeypatch, tmp_path):
    from types import SimpleNamespace

    version = (3, 12, 3)
    monkeypatch.setattr(codegen, "interpreter_version", lambda: version)

    def fake_run(cmd, **kwargs):
        if cmd[0] == "apt":
            (Path(kwargs["cwd"]) / "headers.deb").write_bytes(b"deb")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[0] == "dpkg-deb":
            include = Path(cmd[-1]) / "usr" / "include" / "python3.12"
            include.mkdir(parents=True)
            (include / "Python.h").write_text("")
            (include / "patchlevel.h").write_text('#define PY_VERSION "3.12.2"')
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(codegen.subprocess, "run", fake_run)
    ok, message = codegen._download_headers(tmp_path / "vendor")
    assert not ok and "exact" in message
    assert not (tmp_path / "vendor" / "3.12.3").exists()


def test_unrelated_pyconfig_is_not_added_to_the_include_path(tmp_path):
    version = codegen.interpreter_version()
    include = tmp_path / "usr" / "include" / f"python{version[0]}.{version[1]}"
    include.mkdir(parents=True)
    (include / "Python.h").write_text("")
    (include / "patchlevel.h").write_text(f'#define PY_VERSION "{version[0]}.{version[1]}.{version[2]}"')
    unrelated = tmp_path / "usr" / "include" / "other"
    unrelated.mkdir()
    (unrelated / "pyconfig.h").write_text("")
    paths = codegen._include_paths_for(include)
    assert include in paths
    assert unrelated not in paths


def test_prepare_env_can_forbid_downloads(monkeypatch, tmp_path):
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    cache = tmp_path / "cache"
    cache.mkdir()
    calls = []

    def ensure(allow_download=True):
        calls.append(allow_download)
        return include, "already present"

    monkeypatch.setattr(codegen, "python_include_dir", lambda *args: None)
    monkeypatch.setattr(codegen, "ensure_python_headers", ensure)
    env = codegen.prepare_codegen_env({"TRITON_CACHE_DIR": str(cache)}, allow_download=False)
    assert calls == [False]
    assert str(include) in env["CPATH"]
