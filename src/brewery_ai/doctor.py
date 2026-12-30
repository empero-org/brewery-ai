"""Safe automatic fixes for ``brewery doctor --fix``.

Only touches things that are safe to create or rebuild: the per-user config
directory, the Triton kernel cache directory, and a missing llama.cpp checkout /
``llama-quantize`` binary. It never changes settings, keys, models or data.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sysconfig
from collections.abc import Callable
from pathlib import Path
from typing import Any

LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_REVISION = "0376b39f91ade6d482b3a863771cb18114c6fa9e"
DOCTOR_COMMAND_TIMEOUT_SECONDS = 120


def python_headers_status() -> dict[str, Any]:
    """Are the Python development headers installed?

    Triton and FlashAttention compile C++ extensions against ``Python.h``. Without the
    headers (``python3-dev`` on Debian/Ubuntu, ``python3-devel`` on Fedora, the
    ``python.org`` installer on macOS) a source build fails with an opaque compiler
    error, so the doctor says so up front.

    A copy in Brewery's own per-user cache counts as found - that is what
    :func:`brewery_ai.codegen.ensure_python_headers` puts there when the system
    has none and the package can be fetched without root.
    """
    from brewery_ai.codegen import python_include_dir

    found = python_include_dir()
    if found is not None:
        return {"found": True, "path": str(found), "reason": None}
    include = sysconfig.get_paths().get("include")
    if not include:
        return {"found": False, "path": None, "reason": "this Python has no include directory"}
    return {
        "found": False,
        "path": str(include),
        "reason": f"Python.h is missing from {include} (install the Python development headers)",
    }


def triton_cache_dir() -> Path:
    """Where Triton keeps its compiled kernels.

    Triton writes into ``<TRITON_CACHE_DIR>/<key>/``, so the *cache* subdirectory
    is the one that has to exist and be writable - not just its parent.
    """
    from brewery_ai.codegen import triton_cache_dir as _dir

    return _dir()


def triton_cache_status() -> dict[str, Any]:
    """Is the Triton kernel cache directory usable?

    Triton compiles kernels on first use and needs a writable cache. A missing or
    read-only cache directory shows up much later as an opaque runtime error
    ("Permission denied: .../cache/<hash>").

    When the default directory cannot be used, the report says so *and* whether a
    writable alternative is prepared - the workers are pointed at it.
    """
    path = triton_cache_dir()
    if not path.exists():
        return {"path": str(path), "writable": False, "exists": False, "reason": "does not exist yet"}
    if not path.is_dir():
        return {"path": str(path), "writable": False, "exists": True, "reason": "is not a directory"}
    if not os.access(path, os.W_OK):
        from brewery_ai.codegen import _fallback_cache

        fallback, _message = _fallback_cache(path, f"the Triton cache {path} is not writable")
        return {
            "path": str(path),
            "writable": False,
            "exists": True,
            "reason": "is not writable",
            "fallback": str(fallback) if fallback else None,
        }
    return {"path": str(path), "writable": True, "exists": True, "reason": None}


def fix_config_dir() -> str | None:
    """Create the per-user config directory if it is missing."""
    from brewery_ai.paths import config_dir, ensure_private_dir

    path = config_dir()
    if path.is_dir():
        return None
    ensure_private_dir(path)
    return f"created config directory {path}"


def fix_llama_cpp(
    *,
    runner: Callable[..., Any] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
    target: Path | None = None,
    status_fn: Callable[..., dict[str, Any]] | None = None,
) -> list[str]:
    """Clone or verify the pinned llama.cpp revision, then build ``llama-quantize``."""
    from brewery_ai.train.export import llama_cpp_status

    status_fn = status_fn or llama_cpp_status
    messages: list[str] = []

    def run(cmd: list[str]) -> Any:
        try:
            return runner(cmd, capture_output=True, text=True, timeout=DOCTOR_COMMAND_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(cmd, 124, "", "command timed out")
        except OSError as exc:
            return subprocess.CompletedProcess(cmd, 127, "", str(exc))

    def sync_pinned(root: Path, action: str) -> str | None:
        for cmd, description in (
            (["git", "-C", str(root), "fetch", "--depth", "1", "origin", LLAMA_CPP_REVISION], "fetch pinned revision"),
            (["git", "-C", str(root), "checkout", "--detach", LLAMA_CPP_REVISION], "checkout pinned revision"),
        ):
            proc = run(cmd)
            if getattr(proc, "returncode", 1) != 0:
                return f"could not {description} llama.cpp: {str(getattr(proc, 'stderr', '') or getattr(proc, 'stdout', ''))[:200]}"
        messages.append(f"{action} llama.cpp at {LLAMA_CPP_REVISION}")
        return None

    status = status_fn()
    if not status.get("found"):
        dest = target or (Path.home() / "llama.cpp")
        if not which("git"):
            return ["llama.cpp not found and git is not installed; install git or clone llama.cpp manually"]
        if dest.exists():
            return [f"llama.cpp destination already exists but is not usable: {dest}"]
        proc = run(["git", "clone", "--depth", "1", LLAMA_CPP_URL, str(dest)])
        if getattr(proc, "returncode", 1) != 0:
            return [f"could not clone llama.cpp: {str(getattr(proc, 'stderr', '') or getattr(proc, 'stdout', ''))[:200]}"]
        error = sync_pinned(dest, "cloned")
        if error is not None:
            return [error]
        status = status_fn()
    else:
        root = Path(status["dir"])
        if not which("git"):
            return [f"llama.cpp found at {root} but git is not installed; cannot verify the pinned revision"]
        head = run(["git", "-C", str(root), "rev-parse", "HEAD"])
        current = str(getattr(head, "stdout", "") or "").strip()
        if getattr(head, "returncode", 1) != 0:
            return [f"could not verify the llama.cpp revision at {root}: {str(getattr(head, 'stderr', '') or current)[:200]}"]
        if current != LLAMA_CPP_REVISION:
            error = sync_pinned(root, "checked out")
            if error is not None:
                return [error]
            status = {**status, "quantize_built": False}
    if status.get("found") and not status.get("quantize_built"):
        root = Path(status["dir"])
        if not which("cmake"):
            messages.append("llama.cpp found but llama-quantize is not built and cmake is not installed")
            return messages
        configure = run(["cmake", "-S", str(root), "-B", str(root / "build")])
        if getattr(configure, "returncode", 1) != 0:
            messages.append(f"cmake configure failed: {str(getattr(configure, 'stderr', ''))[:200]}")
            return messages
        build = run(["cmake", "--build", str(root / "build"), "--target", "llama-quantize", "-j"])
        if getattr(build, "returncode", 1) != 0:
            messages.append(f"building llama-quantize failed: {str(getattr(build, 'stderr', ''))[:200]}")
        else:
            messages.append(f"built llama-quantize in {root / 'build'}")
    return messages

def fix_triton_cache_dir() -> str | None:
    """Make the Triton kernel cache usable.

    A missing directory is created. A directory that exists but is not writable
    (it is often root-owned from an earlier install) cannot be fixed by creating
    it again, and changing its permissions is not a safe automatic fix - so a
    writable cache in Brewery's own config directory is prepared instead, and the
    workers are pointed at it.
    """
    from brewery_ai.codegen import ensure_triton_cache

    path, message = ensure_triton_cache()
    if path is None:
        return f"the Triton cache could not be made usable: {message}"
    default = Path(triton_cache_status()["path"])
    if path != default:
        return f"the Triton cache {default} is not writable; using {path} instead"
    if message.startswith("created"):
        return message
    return None


def fix_python_headers() -> str | None:
    """Make this interpreter's ``Python.h`` available.

    The headers are what Triton (and liger-kernel, and torch.compile) compile
    their C launcher against. When the system does not have them, the Debian /
    Ubuntu package that carries them is fetched with ``apt download`` - which
    needs neither root nor a password - and unpacked into Brewery's own config
    directory. The workers then get the directory through ``CPATH``.
    """
    from brewery_ai.codegen import ensure_python_headers, python_include_dir

    if python_include_dir() is not None:
        return None
    include, message = ensure_python_headers(allow_download=True)
    if include is None:
        return f"could not get the Python headers: {message}"
    return f"the Python headers are now available in {include}"

def fix_environment(**kwargs: Any) -> list[str]:
    """Apply every safe fix and return human-readable messages for what changed."""
    messages: list[str] = []
    created = fix_config_dir()
    if created:
        messages.append(created)
    headers = fix_python_headers()
    if headers:
        messages.append(headers)
    triton = fix_triton_cache_dir()
    if triton:
        messages.append(triton)
    messages.extend(fix_llama_cpp(**kwargs))
    return messages
