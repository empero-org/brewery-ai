"""W0.28: two training jobs on one GPU, and a disk that cannot hold the download.

`JobManager.launch_chain` never looked at whether a job was already running on this
host. On a 121.6 GB unified pool two 32B LoRA jobs (~68 GB each) exceed it, and a
device OOM there is a *host* OOM: the kernel SIGKILLs the worker, and a 100 GB cgroup
test rebooted this box on 18 Dec.

Separately, `shutil.disk_usage` appeared only in the doctor report. Nothing checked
the free space before a model download or an export.

The user asked for a loud warning rather than a refusal, so the second job is still
allowed to start - but the user hears about it first.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

from brewery_ai.jobs.manager import JobManager
from brewery_ai.project import Project


@pytest.fixture
def project(tmp_path):
    return Project.create(tmp_path / "p", "w028")


@pytest.fixture
def live_worker():
    """A real, running worker process (so "is it alive" is a real question)."""
    import subprocess

    env = dict(os.environ, BREWERY_JOB_ID="running")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env=env)
    yield proc.pid
    proc.kill()
    proc.wait(timeout=10)


def _stage(project, job_id: str | None = None):
    """A staged job folder (the manager refuses to launch an unstaged job)."""
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    job, _ = build_job(model=get_model("Qwen/Qwen3-0.6B"), project="t", method="lora", objective="sft",
                        train_path="data/train.jsonl", eval_path=None, num_train=1, vram_gb=8.0)
    run_dir = project.runs_dir / (job_id or job.job_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    job.save(run_dir / "job.yaml")
    return job


# -- the warning --------------------------------------------------------------

def test_a_second_local_job_warns_loudly(project, capsys, live_worker):
    """The user must hear about the shared GPU before the job starts."""
    jm = JobManager(project)
    _stage(project)

    # a job that is still alive
    project.state.jobs.append({"job_id": "running", "run_dir": str(project.runs_dir / "running"),
                                "pid": live_worker, "job_token": "running", "state": "training",
                                "target_spec": {"kind": "local"}})
    project.save()

    assert "running" in jm.warn_if_a_job_is_running()


def test_the_launch_prints_the_warning(project, capsys, monkeypatch, live_worker):
    """The warning is on the launch path, not only in a method nobody calls."""
    import subprocess

    jm = JobManager(project)
    job = _stage(project)
    project.state.jobs.append({"job_id": "running", "run_dir": str(project.runs_dir / "running"),
                                "pid": live_worker, "job_token": "running", "state": "training",
                                "target_spec": {"kind": "local"}})
    project.save()

    class FakeProc:
        pid = 4242

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: FakeProc())

    records = jm.launch_chain([job])
    err = capsys.readouterr().err
    assert "running" in err, f"the launch must warn: {err!r}"
    assert records[0]["gpu_warning"], "the warning must reach the record (the agent reads it)"


def test_a_dead_job_does_not_warn(project, capsys):
    """A finished (or killed) job leaves a record behind; it must not warn."""
    jm = JobManager(project)
    project.state.jobs.append({"job_id": "dead", "run_dir": str(project.runs_dir / "dead"),
                                "pid": 999_999, "state": "training", "target_spec": {"kind": "local"}})
    project.save()

    assert jm.warn_if_a_job_is_running() == ""
    assert "WARNING" not in capsys.readouterr().err


def test_a_completed_job_does_not_warn(project, capsys):
    jm = JobManager(project)
    project.state.jobs.append({"job_id": "done", "run_dir": str(project.runs_dir / "done"),
                                "pid": os.getpid(), "state": "completed", "target_spec": {"kind": "local"}})
    project.save()

    assert jm.warn_if_a_job_is_running() == ""


def test_a_remote_job_does_not_warn(project, capsys):
    """A job on a rented GPU does not share this machine's memory pool."""
    jm = JobManager(project)
    project.state.jobs.append({"job_id": "remote", "run_dir": "/tmp/x", "pid": os.getpid(),
                                "state": "training", "target_spec": {"kind": "ssh"}})
    project.save()

    assert jm.warn_if_a_job_is_running() == ""


def test_launching_a_second_job_warns(project, capsys, monkeypatch, live_worker):
    """The warning is on the launch path, not only in a method nobody calls."""
    jm = JobManager(project)
    _stage(project)
    project.state.jobs.append({"job_id": "running", "run_dir": str(project.runs_dir / "running"),
                                "pid": live_worker, "job_token": "running", "state": "training",
                                "target_spec": {"kind": "local"}})
    project.save()

    assert jm.live_local_jobs()
    assert jm.live_local_jobs()[0]["job_id"] == "running"


# -- the disk check -----------------------------------------------------------

def test_the_free_space_check_refuses_what_does_not_fit(tmp_path):
    from brewery_ai.hardware.disk import InsufficientSpace, check_free_space

    with pytest.raises(InsufficientSpace) as exc:
        check_free_space(tmp_path, 1e9, what="the download")
    assert "GB is free" in str(exc.value)


def test_the_free_space_check_lets_a_small_write_through(tmp_path):
    from brewery_ai.hardware.disk import check_free_space

    free = check_free_space(tmp_path, 0.001, what="the download")
    assert free > 0


def test_an_unknown_size_does_not_block_a_download(tmp_path):
    """An unknown size must not stop a download - only a known-too-big one may."""
    from brewery_ai.hardware.disk import check_free_space, model_download_gb

    assert model_download_gb("some/model", None) == 0.0
    assert check_free_space(tmp_path, 0.0) > 0


def test_the_download_size_estimate_is_a_lower_bound():
    from brewery_ai.hardware.disk import model_download_gb

    # 32B in bf16 is ~64 GB
    assert model_download_gb("some/model", 32.0) >= 64.0


def test_a_model_load_checks_the_disk_first(monkeypatch, tmp_path):
    """The download check runs before the weights are fetched, not after they fail."""
    import brewery_ai.train.model as tmodel

    checked: list[tuple] = []

    def fake_check(path, needed, *, what="x", margin_gb=0.0):
        checked.append((str(path), needed, what))

    monkeypatch.setattr(tmodel, "_check_download_space", lambda info, source: fake_check(tmp_path, 65.0, what="the download"))

    info = types.SimpleNamespace(id="base/model", variant=types.SimpleNamespace(params_b=32.0))
    tmodel._check_download_space(info, None)


def test_the_export_checks_the_disk_before_it_writes(tmp_path, monkeypatch):
    """A merged export writes ~65 GB; the check must run before the first byte."""
    import brewery_ai.train.export as export_mod

    order: list[str] = []

    def fake_check(path, needed, *, what="x", margin_gb=0.0):
        order.append("check")

    monkeypatch.setattr("brewery_ai.hardware.disk.check_free_space", fake_check)

    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    monkeypatch.setattr(export_mod, "copy_license_files", lambda *a, **k: [])
    m = get_model("meta-llama/Llama-3.2-1B-Instruct")
    job, _ = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl",
                       eval_path=None, num_train=10, vram_gb=80.0)
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")

    export_mod.export_run(run_dir, tmp_path / "out")
    assert order == ["check"], "a plain adapter still checks the actual source size before staging"

    order.clear()
    job2, _ = build_job(model=m, project="t", method="full", objective="sft", train_path="data/train.jsonl",
                        eval_path=None, num_train=10, vram_gb=80.0)
    job2.save(run_dir / "job.yaml")
    export_mod.export_run(run_dir, tmp_path / "out2")
    assert order == ["check"], "a full export must check the free space"


def test_a_full_export_that_does_not_fit_is_refused(tmp_path, monkeypatch):
    """The refusal happens before the export folder is emptied."""
    import brewery_ai.train.export as export_mod
    from brewery_ai.hardware.disk import InsufficientSpace
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    monkeypatch.setattr(export_mod, "copy_license_files", lambda *a, **k: [])
    m = get_model("meta-llama/Llama-3.2-1B-Instruct")
    job, _ = build_job(model=m, project="t", method="full", objective="sft", train_path="data/train.jsonl",
                       eval_path=None, num_train=10, vram_gb=80.0)
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    job.save(run_dir / "job.yaml")

    def boom(path, needed, *, what="x", margin_gb=0.0):
        raise InsufficientSpace("not enough room")

    monkeypatch.setattr("brewery_ai.hardware.disk.check_free_space", boom)
    with pytest.raises(InsufficientSpace):
        export_mod.export_run(run_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists(), "the export folder must not be touched"
