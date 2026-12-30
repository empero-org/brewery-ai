"""Job-submission targets for notebook GPU platforms - Colab and Kaggle (roadmap P5.1 / P5.2).

``LocalTarget`` / ``SSHTarget`` (``remote/target.py``) are **command-based**: a shell you
``run``/``put``/``get`` over. Colab and Kaggle are not - you hand them a training script,
they execute it on their GPU as a **notebook/job**, and you poll + fetch artifacts. Forcing
them into the command interface would be unfaithful, so this module is the separate
integration model they need: a small ``NotebookPlatform`` protocol plus
``ColabPlatform`` / ``KagglePlatform``.

**Verification status.** The orchestration (``run_notebook_job``), the shared submission payload
(``build_training_notebook``) and the Kaggle wiring (kernel metadata, status mapping, CLI command
construction) are real and unit-tested - ``KagglePlatform`` drives the official ``kaggle`` CLI with
an injectable runner, but an end-to-end push needs credentials + a real account (unverified here).
``ColabPlatform`` stays scaffolding: Google ships no official headless API to run a Colab notebook
(see its docstring). The remaining work is to wire the real submission API.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from brewery_ai import about


@dataclass
class NotebookJob:
    """A submitted notebook job and its lifecycle state."""

    id: str
    platform: str
    status: str = "queued"  # queued | running | succeeded | failed | unknown
    error: str | None = None
    artifacts: list[str] = field(default_factory=list)

    @property
    def terminal(self) -> bool:
        return self.status in ("succeeded", "failed")


class NotebookPlatform(Protocol):
    """Where a training notebook runs. Implementations wrap one platform's job API."""

    name: str

    def available(self) -> bool:
        """True when the platform SDK + credentials are present on this machine."""
        ...

    def submit(self, script: str, files: dict[str, str] | None = None, *, gpu: str = "T4", timeout: float = 3600.0) -> NotebookJob: ...

    def poll(self, job: NotebookJob) -> NotebookJob: ...

    def fetch(self, job: NotebookJob, dest: str) -> str: ...

    def terminate(self, job: NotebookJob) -> None: ...


def build_training_notebook(script: str, *, setup: str = "") -> dict[str, Any]:
    """Assemble an ``.ipynb`` (nbformat 4) that optionally runs ``setup`` then ``script``.

    Both Colab and Kaggle execute notebooks, so this is the shared submission payload. Data
    files are attached separately (a Kaggle dataset / Colab file upload) - embedding megabytes
    of training data in cells is impractical. Pure JSON, so it is unit-tested here; pushing it
    to a runtime is the platform's job.
    """

    def cell(src: str) -> dict[str, Any]:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}

    cells: list[dict[str, Any]] = []
    if setup.strip():
        cells.append(cell(setup))
    cells.append(cell(script))
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": cells,
    }



NOTEBOOK_SETUP = f'!pip install -q "{about.INSTALL_TRAIN}"'
NOTEBOOK_SCRIPT = 'import subprocess, sys\nsubprocess.run([sys.executable, "-m", "brewery_ai", "train", "job.yaml"], check=True)'


def stage_payload(run_dir: str | Path, *, max_bytes: int = 2_000_000) -> dict[str, str]:
    """Files to ship beside the notebook for a staged run: job.yaml plus the small text files under data/."""

    run_dir = Path(run_dir)
    files: dict[str, str] = {}
    job_yaml = run_dir / "job.yaml"
    if job_yaml.exists():
        files["job.yaml"] = job_yaml.read_text(encoding="utf-8")
    data_dir = run_dir / "data"
    if data_dir.is_dir():
        for p in sorted(data_dir.rglob("*")):
            if p.is_file() and p.stat().st_size <= max_bytes:
                files[p.relative_to(run_dir).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
    return files


def run_notebook_job(
    platform: NotebookPlatform,
    script: str,
    files: dict[str, str] | None = None,
    *,
    gpu: str = "T4",
    timeout: float = 3600.0,
    poll_interval: float = 5.0,
    dest: str | None = None,
    on_status: Any = None,
    clock: Any = time.monotonic,
    sleep: Any = time.sleep,
) -> NotebookJob:
    """Submit ``script`` to ``platform``, poll until it is terminal or ``timeout``, fetch artifacts.

    The state machine is real and tested (with an injected ``clock``/``sleep`` and a fake
    platform); only the platform's own SDK calls are scaffolding. On timeout the job is
    terminated so a forgotten notebook does not keep billing.
    """
    job = platform.submit(script, files, gpu=gpu, timeout=timeout)
    if on_status:
        on_status(job.status)
    deadline = clock() + timeout
    while not job.terminal:
        if clock() >= deadline:
            platform.terminate(job)
            job.status = "failed"
            job.error = job.error or f"timed out after {timeout:g}s"
            if on_status:
                on_status(job.status)
            return job
        sleep(poll_interval)
        job = platform.poll(job)
        if on_status:
            on_status(job.status)
    if job.status == "succeeded" and dest is not None:
        platform.fetch(job, dest)
    return job


class _SdkRequiredPlatform:
    """Shared skeleton for the notebook platforms: ``available()`` guards the SDK import and
    every job call raises a clear "wire the SDK" error, because the live API needs an account.
    """

    name = "notebook"

    def _sdk_module(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def available(self) -> bool:
        try:
            __import__(self._sdk_module())
            return True
        except Exception:
            return False

    def _need(self) -> None:  # pragma: no cover - scaffolding boundary
        raise NotImplementedError(
            f"{self.name} job submission is unverified scaffolding: it needs the {self._sdk_module()} SDK "
            "plus a real account. Wire submit/poll/fetch/terminate here; "
            "the orchestration in run_notebook_job and the notebook payload are already in place."
        )

    def submit(self, script, files=None, *, gpu="T4", timeout=3600.0):  # pragma: no cover
        build_training_notebook(script)  # payload is ready; only the push is missing
        self._need()

    def poll(self, job):  # pragma: no cover
        self._need()

    def fetch(self, job, dest):  # pragma: no cover
        self._need()

    def terminate(self, job):  # pragma: no cover
        self._need()


class ColabPlatform(_SdkRequiredPlatform):
    """Run training as a Colab notebook on a Google GPU runtime (free tier: T4). P5.1.

    Unlike Kaggle, Google ships **no official headless API** to execute a notebook on a Colab
    runtime. The available paths are browser automation against the Colab UI (fragile, and
    outside the supported surface), Colab Enterprise (a different, paid product with an API),
    or a human opening the notebook. So the payload and the orchestration around it are real
    and tested, while submit/poll/fetch stay marked scaffolding until a sanctioned execution
    path exists.
    """

    name = "colab"

    def _sdk_module(self) -> str:
        return "google.colab"


_KAGGLE_STATUS = {
    "queued": "queued",
    "competing": "running",
    "running": "running",
    "complete": "succeeded",
    "success": "succeeded",
    "error": "failed",
    "failed": "failed",
    "cancel": "failed",
    "cancelled": "failed",
}


def kaggle_kernel_meta(owner: str, slug: str, *, title: str | None = None, gpu: bool = True, is_private: bool = True) -> dict[str, Any]:
    """The ``kernel-meta.json`` that ``kaggle kernels push`` needs beside the notebook.

    ``enable_gpu`` requests Kaggle's free GPU session (T4/x2); kernels stay private unless asked
    otherwise. Pure data, so it is unit-tested - the push itself is the platform's job.
    """
    return {
        "id": f"{owner}/{slug}",
        "title": title or slug.replace("-", " ").replace("_", " ").title(),
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def map_kaggle_status(raw: str) -> str:
    """Map a ``kaggle kernels status`` output onto a :class:`NotebookJob` status.

    The CLI prints either a bare state (``KernelStatus.COMPETING``) or JSON
    (``{"status": "KernelStatus.COMPLETE", ...}``) depending on version; unknown or empty output
    maps to ``unknown`` so the orchestrator keeps polling instead of guessing.
    """
    text = (raw or "").strip().lower()
    if not text:
        return "unknown"
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            text = str(data.get("status", "")).lower()
    except (json.JSONDecodeError, ValueError):
        pass
    text = text.replace("kernelstatus.", "").strip()
    return _KAGGLE_STATUS.get(text, "unknown")


class KagglePlatform:
    """Run training as a Kaggle kernel (notebook) on Kaggle's free T4/x2 GPU session. P5.2.

    Wired against the official ``kaggle`` CLI (``kernels push`` / ``kernels status`` /
    ``kernels output``). Needs ``pip install kaggle`` plus credentials
    (``~/.kaggle/kaggle.json`` or ``KAGGLE_USERNAME``/``KAGGLE_KEY``); :meth:`available` checks
    both. Payload assembly, status mapping and command construction are unit-tested with an
    injected ``runner``; an end-to-end run needs a real Kaggle account and is unverified here.

    Kaggle offers **no API to cancel a running kernel**, so :meth:`terminate` is a documented
    no-op: a timed-out job keeps running until it finishes or errors on Kaggle's side.
    """

    name = "kaggle"

    def __init__(self, owner: str, slug: str, *, runner: Any = None, workdir: str | Path = ".kaggle_kernel"):
        self.owner = owner
        self.slug = slug
        self._runner = runner  # callable(list[str], **kw) -> CompletedProcess; defaults to subprocess.run
        self.workdir = Path(workdir)

    @property
    def kernel_id(self) -> str:
        return f"{self.owner}/{self.slug}"

    def available(self) -> bool:
        try:
            import kaggle  # noqa: F401
        except ImportError:
            return False
        return (Path.home() / ".kaggle" / "kaggle.json").exists() or bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))

    def _run(self, args: list[str], timeout: float = 300.0):
        runner = self._runner or subprocess.run
        res = runner(args, capture_output=True, text=True, timeout=timeout)
        if getattr(res, "returncode", 1) != 0:
            tail = ((getattr(res, "stderr", "") or "") + (getattr(res, "stdout", "") or "")).strip()[-400:]
            raise RuntimeError(f"`kaggle {' '.join(args[:3])}` failed: {tail}")
        return res

    def _need(self) -> None:
        if not self.available():
            raise RuntimeError("the Kaggle target needs `pip install kaggle` + credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)")

    def submit(self, script: str, files: dict[str, str] | None = None, *, gpu: str = "T4", timeout: float = 3600.0) -> NotebookJob:
        self._need()
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / "notebook.ipynb").write_text(json.dumps(build_training_notebook(script)), encoding="utf-8")
        meta = kaggle_kernel_meta(self.owner, self.slug, gpu=str(gpu).strip().upper() not in ("", "NONE", "FALSE", "0"))
        (self.workdir / "kernel-meta.json").write_text(json.dumps(meta), encoding="utf-8")
        for name, content in (files or {}).items():  # extra files travel beside the notebook
            dest = self.workdir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        self._run(["kaggle", "kernels", "push", "-p", str(self.workdir)], timeout=timeout)
        return NotebookJob(id=self.kernel_id, platform=self.name, status="queued")

    def poll(self, job: NotebookJob) -> NotebookJob:
        self._need()
        res = self._run(["kaggle", "kernels", "status", job.id], timeout=120.0)
        job.status = map_kaggle_status(res.stdout or "")
        return job

    def fetch(self, job: NotebookJob, dest: str) -> str:
        self._need()
        dest_path = Path(dest)
        dest_path.mkdir(parents=True, exist_ok=True)
        self._run(["kaggle", "kernels", "output", job.id, "-p", str(dest_path)], timeout=3600.0)
        job.artifacts = sorted(str(p) for p in dest_path.iterdir())
        return dest

    def terminate(self, job: NotebookJob) -> None:
        # Kaggle has no cancel/stop API for a running kernel, and deleting the kernel would
        # destroy its record (and any outputs), so a timeout leaves the run to finish on its own.
        return None