"""P5.1 / P5.2: the notebook (Colab/Kaggle) job-submission interface.

The orchestration (``run_notebook_job``) and the shared ``.ipynb`` payload are real and tested
against a fake platform. ``KagglePlatform`` is wired to the official kaggle CLI (kernel metadata,
status mapping and command construction are unit-tested with an injected runner - an end-to-end
push needs a real account), while ``ColabPlatform`` remains the documented scaffolding boundary
(Google ships no official headless Colab API; it raises a clear "wire the SDK" error).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brewery_ai.remote.notebook import (
    ColabPlatform,
    KagglePlatform,
    NotebookJob,
    build_training_notebook,
    kaggle_kernel_meta,
    map_kaggle_status,
    run_notebook_job,
)


class FakePlatform:
    name = "fake"

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)  # one status per poll
        self.calls = []

    def available(self):
        return True

    def submit(self, script, files=None, *, gpu="T4", timeout=3600.0):
        self.calls.append(("submit", gpu))
        return NotebookJob(id="j1", platform="fake", status="queued")

    def poll(self, job):
        self.calls.append("poll")
        job.status = self.outcomes.pop(0) if self.outcomes else "running"
        return job

    def fetch(self, job, dest):
        self.calls.append(("fetch", dest))
        job.artifacts = [dest]
        return dest

    def terminate(self, job):
        self.calls.append("terminate")
        job.status = "failed"


def test_build_training_notebook_is_valid_nbformat():
    nb = build_training_notebook("print('hi')", setup="!pip install x")
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    assert "pip install" in "".join(nb["cells"][0]["source"])
    assert "print('hi')" in "".join(nb["cells"][-1]["source"])
    assert len(nb["cells"]) == 2  # setup + script
    assert len(build_training_notebook("x")["cells"]) == 1  # no setup -> one cell


def test_run_notebook_job_success_fetches():
    f = FakePlatform(["running", "succeeded"])
    job = run_notebook_job(f, "train.py", gpu="T4", dest="/out", poll_interval=0)
    assert job.status == "succeeded" and job.terminal
    assert ("submit", "T4") in f.calls and "poll" in f.calls and ("fetch", "/out") in f.calls
    assert job.artifacts == ["/out"]


def test_run_notebook_job_failure_does_not_fetch():
    f = FakePlatform(["failed"])
    job = run_notebook_job(f, "s", poll_interval=0)
    assert job.status == "failed"
    assert not any(c == "fetch" or (isinstance(c, tuple) and c[0] == "fetch") for c in f.calls)


def test_run_notebook_job_timeout_terminates():
    t = [0.0]
    f = FakePlatform(["running"])  # never completes
    job = run_notebook_job(f, "s", timeout=10, poll_interval=1, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s + 1))
    assert job.status == "failed" and "timed out" in job.error
    assert "terminate" in f.calls  # a timed-out notebook is torn down, not left billing


def test_platforms_expose_their_availability_guards():
    assert ColabPlatform().name == "colab" and KagglePlatform("a", "b").name == "kaggle"
    assert isinstance(ColabPlatform().available(), bool) and isinstance(KagglePlatform("a", "b").available(), bool)


def test_colab_calls_are_unverified_scaffolding():
    # Google ships no official headless Colab API - submit/poll/fetch stay marked scaffolding
    plat = ColabPlatform()
    job = NotebookJob(id="x", platform=plat.name)
    with pytest.raises(NotImplementedError):
        plat.submit("s")
    with pytest.raises(NotImplementedError):
        plat.poll(job)
    with pytest.raises(NotImplementedError):
        plat.fetch(job, "/out")
    with pytest.raises(NotImplementedError):
        plat.terminate(job)


def test_kaggle_kernel_meta_is_push_ready():
    meta = kaggle_kernel_meta("acme", "my-brew", gpu=True)
    assert meta["id"] == "acme/my-brew" and meta["code_file"] == "notebook.ipynb"
    assert meta["enable_gpu"] is True and meta["is_private"] is True and meta["kernel_type"] == "notebook"
    assert meta["title"] == "My Brew"  # humanised slug


def test_map_kaggle_status_variants():
    assert map_kaggle_status("KernelStatus.COMPETING") == "running"
    assert map_kaggle_status('{"status": "KernelStatus.COMPLETE", "lastOutputTime": "x"}') == "succeeded"
    assert map_kaggle_status("queued") == "queued"
    assert map_kaggle_status("error") == "failed"
    assert map_kaggle_status("cancel") == "failed"
    assert map_kaggle_status("") == "unknown" and map_kaggle_status("something-new") == "unknown"


def test_kaggle_platform_full_flow_with_fake_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(KagglePlatform, "available", lambda self: True)
    calls: list[list[str]] = []

    class Res:
        def __init__(self, out=""):
            self.stdout, self.stderr, self.returncode = out, "", 0

    def runner(args, **kw):
        calls.append(list(args))
        if "status" in args:
            return Res('{"status": "KernelStatus.RUNNING"}')
        if "output" in args:  # emulate `kaggle kernels output` dropping files into dest
            out = Path(args[-1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.txt").write_text("done", encoding="utf-8")
        return Res("")

    work = tmp_path / "kernel"
    plat = KagglePlatform("acme", "brew-run", runner=runner, workdir=work)
    job = plat.submit("print('brew')", {"extra.txt": "data"}, gpu="T4")
    assert job.id == "acme/brew-run" and job.status == "queued"
    assert calls[0][:3] == ["kaggle", "kernels", "push"]
    nb = json.loads((work / "notebook.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and "print('brew')" in "".join(nb["cells"][-1]["source"])
    assert json.loads((work / "kernel-meta.json").read_text(encoding="utf-8"))["enable_gpu"] is True
    assert (work / "extra.txt").read_text(encoding="utf-8") == "data"  # extra files travel along

    job = plat.poll(job)
    assert job.status == "running" and calls[1][:3] == ["kaggle", "kernels", "status"]

    dest = tmp_path / "out"
    plat.fetch(job, str(dest))
    assert calls[2][:3] == ["kaggle", "kernels", "output"]
    assert job.artifacts and job.artifacts[0].endswith("result.txt")
    assert plat.terminate(job) is None  # documented no-op: Kaggle cannot cancel a running kernel


def test_kaggle_platform_without_credentials_raises_clearly(monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(KagglePlatform, "available", lambda self: False)
    plat = KagglePlatform("a", "b")
    job = NotebookJob(id="a/b", platform="kaggle")
    for call in (lambda: plat.submit("s"), lambda: plat.poll(job), lambda: plat.fetch(job, "/out")):
        with pytest.raises(RuntimeError, match="kaggle"):
            call()
    assert plat.terminate(job) is None  # terminate never needs credentials (it's a no-op)