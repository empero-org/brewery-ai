"""Make Triton's kernel compilation work on a machine that lacks the Python headers.

Triton (and every library built on it - liger-kernel, torch.compile's inductor,
FlashAttention) compiles a small C launcher against ``Python.h`` before it can
emit a kernel for the GPU. Without the headers the compile fails with an opaque
C error::

    triton/backends/nvidia/driver.c:9:10: fatal error: Python.h: No such file or directory

There is a second, quieter problem: Triton writes its compiled kernels into
``~/.triton/cache``. If that directory is not writable (it often is not - it may
be root-owned from an earlier install), the first kernel launch fails with a
permission error instead.

This module fixes both, without root and without the user hunting for packages:

* :func:`python_include_dir` finds the headers - the ones the interpreter was
  built with, a copy in a per-user cache, or a downloaded Debian/Ubuntu package;
* :func:`ensure_triton_cache` makes sure the cache directory is writable;
* :func:`prepare_codegen_env` returns the environment a worker needs.

The headers are matched on the **exact interpreter version**: a ``Python.h``
from a different patch release can disagree about the ABI, and compiling against
the wrong one is worse than not compiling at all.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

#: Where a downloaded header package is kept (per user, no root needed).
VENDOR_DIR_NAME = "python-headers"
FAILED_DOWNLOAD_TTL_SECONDS = 3600

#: The interpreter this module is running under, as ``(major, minor, micro)``.
def interpreter_version() -> tuple[int, int, int]:
    """The running interpreter's version as ``(major, minor, micro)``.

    ``sysconfig.get_python_version()`` only reports "3.12"; the patch level matters
    because the headers are matched on it.
    """
    return (sys.version_info[0], sys.version_info[1], sys.version_info[2])


def vendor_dir() -> Path:
    """Where the headers are cached when they are not installed system-wide."""
    from brewery_ai.paths import config_dir

    return config_dir() / VENDOR_DIR_NAME


def _header_version(include: Path) -> tuple[int, int, int] | None:
    """The version a ``Python.h`` belongs to, read from ``patchlevel.h``."""
    patchlevel = include / "patchlevel.h"
    if not patchlevel.exists():
        return None
    try:
        text = patchlevel.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r'#\s*define\s+PY_VERSION\s+"(\d+)\.(\d+)\.(\d+)"', text)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    parts = []
    for name in ("PY_MAJOR_VERSION", "PY_MINOR_VERSION", "PY_MICRO_VERSION"):
        part = re.search(rf'#\s*define\s+{name}\s+(\d+)', text)
        if not part:
            return None
        parts.append(int(part.group(1)))
    return (parts[0], parts[1], parts[2])


def _with_base(func: Any, base: Mapping[str, str] | None) -> Any:
    """Call legacy zero-argument discovery doubles as well as base-aware functions."""
    if base is None:
        return func()
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func(base)
    return func() if not parameters or all(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()) else func(base)


def _has_header(include: Path) -> bool:
    return (include / "Python.h").is_file()


def _header_matches(include: Path, version: tuple[int, int, int]) -> bool:
    """An unknown or unreadable patchlevel is not proof of ABI compatibility."""
    return _has_header(include) and _header_version(include) == version


def system_include_dir() -> Path | None:
    """The include directory the interpreter itself expects, if it has headers."""
    include = sysconfig.get_paths().get("include")
    if not include:
        return None
    path = Path(include)
    if not _header_matches(path, interpreter_version()):
        return None
    return path


def vendored_include_dir() -> Path | None:
    """The headers in the per-user cache, if they are there and match.

    The layout is ``<vendor>/<major>.<minor>.<micro>/usr/include/python<major>.<minor>/``,
    which is where the Debian package puts them.
    """
    root = vendor_dir()
    if not root.is_dir():
        return None
    want = interpreter_version()
    for version_dir in sorted(root.iterdir()):
        if not version_dir.is_dir():
            continue
        include = _find_include_under(version_dir, want)
        if include is not None and _header_matches(include, want):
            return include
    return None


def cpath_include_dir(base: Mapping[str, str] | None = None) -> Path | None:
    """A usable include directory already on ``CPATH``, if there is one.

    The environment may already carry the headers (a site that puts them there, or
    a previous run). Downloading a second copy when one is already on the path
    would be waste.
    """
    want = interpreter_version()
    env = base if base is not None else os.environ
    for entry in env.get("CPATH", "").split(os.pathsep):
        if not entry:
            continue
        candidate = Path(entry)
        if not candidate.is_dir():
            continue
        if _header_matches(candidate, want):
            return candidate
    return None


def python_include_dir(base: Mapping[str, str] | None = None) -> Path | None:
    """The include directory holding this interpreter's exact ``Python.h``, if present."""
    if base is not None:
        from_base = cpath_include_dir(base)
        if from_base is not None:
            return from_base
    return system_include_dir() or cpath_include_dir(base) or vendored_include_dir()


def _apt_package_name(version: tuple[int, int, int]) -> str:
    """The Debian/Ubuntu package that carries the headers for this interpreter."""
    return f"libpython{version[0]}.{version[1]}-dev"


@contextlib.contextmanager
def _download_lock(dest: Path) -> Iterator[None]:
    """Serialize package downloads across workers with flock or Windows msvcrt."""
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".download.lock").open("a+") as handle:
        fcntl_mod: Any = None
        msvcrt_mod: Any = None
        try:
            import fcntl as fcntl_mod
        except ImportError:
            pass
        try:
            import msvcrt as msvcrt_mod
        except ImportError:
            pass
        locked_fcntl = False
        locked_msvcrt = False
        if fcntl_mod is not None:
            fcntl_mod.flock(handle.fileno(), fcntl_mod.LOCK_EX)
            locked_fcntl = True
        elif msvcrt_mod is not None:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write("0")
                handle.flush()
            handle.seek(0)
            msvcrt_mod.locking(handle.fileno(), msvcrt_mod.LK_LOCK, 1)
            locked_msvcrt = True
        try:
            yield
        finally:
            if locked_fcntl:
                fcntl_mod.flock(handle.fileno(), fcntl_mod.LOCK_UN)
            elif locked_msvcrt:
                handle.seek(0)
                msvcrt_mod.locking(handle.fileno(), msvcrt_mod.LK_UNLCK, 1)


def _download_headers(dest: Path) -> tuple[bool, str]:
    """Download and atomically install headers matching the exact interpreter patch."""
    version = interpreter_version()
    package = _apt_package_name(version)
    with _download_lock(dest):
        # Another worker may have completed the download while we waited for the lock.
        existing = vendored_include_dir()
        if existing is not None:
            return True, f"the Python headers are in {existing}"
        work = Path(tempfile.mkdtemp(prefix=".download-", dir=dest))
        staging: Path | None = None
        backup: Path | None = None
        try:
            proc = subprocess.run(
                ["apt", "download", package], cwd=str(work), capture_output=True, text=True, timeout=120,
            )
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout).strip()[-300:] or f"apt download {package} failed"
            debs = sorted(work.glob("*.deb"))
            if not debs:
                return False, f"apt download {package} produced no package file"
            staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=dest))
            for deb in debs:
                proc = subprocess.run(
                    ["dpkg-deb", "-x", str(deb), str(staging)], capture_output=True, text=True, timeout=120,
                )
                if proc.returncode != 0:
                    return False, (proc.stderr or proc.stdout).strip()[-300:]
            include = _find_include_under(staging, version)
            if include is None:
                return False, f"the downloaded package has no exact Python {version[0]}.{version[1]}.{version[2]} headers"
            relative = include.relative_to(staging)
            target = dest / f"{version[0]}.{version[1]}.{version[2]}"
            if target.exists():
                backup = target.with_name(f".{target.name}.backup-{uuid4().hex}")
                target.rename(backup)
            try:
                staging.rename(target)
            except BaseException:
                if backup is not None and not target.exists():
                    backup.rename(target)
                    backup = None
                raise
            if backup is not None and target.exists():
                shutil.rmtree(backup, ignore_errors=True)
                backup = None
            return True, f"downloaded the Python headers into {target / relative}"
        except FileNotFoundError as exc:
            return False, f"cannot fetch the Python headers: {exc}"
        except subprocess.TimeoutExpired:
            return False, "the download of the Python headers timed out"
        except OSError as exc:
            return False, f"cannot fetch the Python headers: {exc}"
        finally:
            shutil.rmtree(work, ignore_errors=True)
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)


def _find_include_under(root: Path, version: tuple[int, int, int]) -> Path | None:
    """The include directory with the headers, wherever the package put it.

    A Debian package unpacks into ``usr/include/python3.12/``, so the headers are
    one or two levels below the extraction root.
    """
    names = {f"python{version[0]}.{version[1]}"}
    candidates = [root]
    if root.is_dir():
        candidates.extend(sorted(root.iterdir()))
    for candidate in candidates:
        include = candidate / "include"
        if not include.is_dir():
            continue
        if _header_matches(include, version):
            return include
        for nested in sorted(include.iterdir()):
            if nested.is_dir() and nested.name in names and _header_matches(nested, version):
                return nested
    return None


def _failure_marker(dest: Path) -> Path:
    version = interpreter_version()
    return dest / f"download-failed-{version[0]}.{version[1]}.{version[2]}.json"


def _cached_failure(marker: Path) -> str | None:
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        age = time.time() - float(data["time"])
        if age > FAILED_DOWNLOAD_TTL_SECONDS:
            return None
        message = str(data["message"]).strip()
        return message or "the Python headers could not be downloaded earlier"
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _remember_failure(marker: Path, message: str) -> None:
    temporary = marker.with_name(f".{marker.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps({"time": time.time(), "message": message}), encoding="utf-8")
        temporary.replace(marker)
    except OSError:
        with contextlib.suppress(OSError):
            temporary.unlink()


def ensure_python_headers(*, allow_download: bool = True, base: Mapping[str, str] | None = None) -> tuple[Path | None, str]:
    """Make an exact-patch ``Python.h`` available, with bounded failure caching.

    Failure markers are per Python version and expire after an hour, so a transient
    network/package problem does not permanently disable later retries.
    """
    found = _with_base(python_include_dir, base)
    if found is not None:
        return found, f"the Python headers are in {found}"
    if not allow_download:
        return None, "the Python headers are missing"
    dest = vendor_dir()
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return None, f"could not create {dest}: {exc}"
    marker = _failure_marker(dest)
    cached = _cached_failure(marker)
    if cached is not None:
        return None, cached
    ok, message = _download_headers(dest)
    if not ok:
        _remember_failure(marker, message)
        return None, message
    include = vendored_include_dir()
    if include is None:
        message = "the headers were downloaded but no exact Python.h was found"
        _remember_failure(marker, message)
        return None, message
    with contextlib.suppress(OSError):
        marker.unlink()
    return include, message

def triton_cache_dir(base: Mapping[str, str] | None = None) -> Path:
    """The directory Triton writes its compiled kernels into.

    Triton creates one subdirectory per kernel key inside it, so this directory
    has to exist and be writable. With ``TRITON_CACHE_DIR`` set, that is the
    directory itself; without it, Triton uses ``~/.triton/cache``.
    """
    override = (base if base is not None else os.environ).get("TRITON_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".triton" / "cache"


def ensure_triton_cache(base: Mapping[str, str] | None = None) -> tuple[Path | None, str]:
    """Make sure the Triton cache directory exists and is writable.

    Returns ``(path, message)``. ``path`` is None when the cache cannot be made
    writable and no alternative was found.
    """
    path = _with_base(triton_cache_dir, base)
    if path.exists() and not path.is_dir():
        return None, f"{path} exists but is not a directory"
    if not path.exists():
        # The usual case on a fresh machine: create it where Triton expects it.
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return _fallback_cache(path, f"the Triton cache {path} could not be created: {exc}")
        return path, f"created the Triton cache directory {path}"
    if os.access(path, os.W_OK):
        return path, f"the Triton cache is writable ({path})"
    # It exists but is not writable (it is often root-owned): a per-user cache in
    # the config directory is always available, and pointing TRITON_CACHE_DIR at it
    # is enough.
    return _fallback_cache(path, f"the Triton cache {path} is not writable")


def _fallback_cache(default: Path, reason: str) -> tuple[Path | None, str]:
    """A writable cache in Brewery's own config directory, when the default is not."""
    fallback = vendor_dir().parent / "triton-cache"
    try:
        fallback.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return None, f"{reason} and {fallback} could not be created: {exc}"
    if not os.access(fallback, os.W_OK):
        return None, f"{reason} and {fallback} is not writable either"
    return fallback, f"{reason}; use {fallback} instead"


def _ensure_headers(allow_download: bool, base: Mapping[str, str]) -> tuple[Path | None, str]:
    """Call ensure_python_headers while tolerating legacy zero-base test doubles."""
    try:
        parameters = inspect.signature(ensure_python_headers).parameters
    except (TypeError, ValueError):
        return ensure_python_headers(allow_download=allow_download)
    accepts_base = "base" in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if accepts_base:
        return ensure_python_headers(allow_download=allow_download, base=base)
    return ensure_python_headers(allow_download=allow_download)


def prepare_codegen_env(base: Mapping[str, str] | None = None, *, allow_download: bool = True) -> dict[str, str]:
    """Return a worker environment with exact headers and a usable Triton cache.

    Failures are exceptions rather than silently returning an environment that will
    fail at the first kernel compilation. Set ``allow_download=False`` to forbid
    package-manager network access and require headers to be prepared beforehand.
    """
    env = dict(base if base is not None else os.environ)
    include = _with_base(python_include_dir, env)
    if include is None:
        include, message = _ensure_headers(allow_download, env)
        if include is None:
            raise RuntimeError(f"Python headers are unavailable: {message}")
    default = Path(sysconfig.get_paths()["include"])
    if include != default:
        paths = _include_paths_for(include)
        existing = env.get("CPATH", "").split(os.pathsep) if env.get("CPATH") else []
        env["CPATH"] = os.pathsep.join([*(str(path) for path in paths), *existing])

    cache = _with_base(triton_cache_dir, env)
    if not cache.is_dir() or not os.access(cache, os.W_OK):
        fallback, message = ensure_triton_cache(env)
        if fallback is None:
            raise RuntimeError(f"Triton cache is unavailable: {message}")
        env["TRITON_CACHE_DIR"] = str(fallback)
    return env

def _pyconfig_matches(candidate: Path, include: Path, version: tuple[int, int, int]) -> bool:
    """Only accept pyconfig.h from the matching version or a known multiarch layout."""
    parent = candidate.parent
    version_names = {f"python{version[0]}.{version[1]}", f"python{version[0]}.{version[1]}t"}
    if parent == include:
        return True
    if parent.name in version_names or parent.parent.name in version_names:
        header_version = _header_version(parent)
        return header_version in (None, version)
    if "linux-gnu" in parent.name and parent.parent == include:
        return _header_version(include) == version
    for directory in (parent, parent.parent):
        if _header_version(directory) == version:
            return True
    return False


def _include_paths_for(include: Path) -> list[Path]:
    """Include the versioned dir and the actual directory containing ``pyconfig.h``.

    Both spellings occur in supported layouts (relative ``pyconfig.h`` and a
    multiarch-qualified include), so retain the include root as a fallback too.
    """
    paths = [include]
    root = include.parent
    if not root.is_dir():
        return paths
    version = interpreter_version()
    for candidate in sorted(root.rglob("pyconfig.h")):
        if not _pyconfig_matches(candidate, include, version):
            continue
        for path in (candidate.parent, root):
            if path not in paths:
                paths.append(path)
    return paths

def codegen_readiness() -> dict[str, object]:
    """A short report of what Triton codegen needs and what is missing."""
    include = python_include_dir()
    cache = triton_cache_dir()
    cache_ok = cache.is_dir() and os.access(cache, os.W_OK)
    return {
        "headers": str(include) if include else None,
        "headers_ok": include is not None,
        "cache": str(cache),
        "cache_ok": cache_ok,
        "version": interpreter_version(),
    }

