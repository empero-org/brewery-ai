"""Notebook target entry points: payload staging, the Kaggle CLI wrapper, brewery notebook and the agent tool."""

from __future__ import annotations

import json
from types import SimpleNamespace

from brewery_ai.remote import notebook as nb


def _staged_run(tmp_path):
    run_dir = tmp_path / "runs" / "tiny-lora"
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "job.yaml").write_text("job_id: tiny-lora" + chr(10), encoding="utf-8")
    (run_dir / "data" / "train.jsonl").write_text("{""messages"": []}" + chr(10), encoding="utf-8")
    return run_dir


def test_stage_payload_collects_the_job_and_small_data_files(tmp_path):
    run_dir = _staged_run(tmp_path)
    (run_dir / "data" / "huge.bin").write_bytes(b"x" * 100)
    files = nb.stage_payload(run_dir, max_bytes=50)
    assert set(files) == {"job.yaml", "data/train.jsonl"}


def test_kaggle_submit_writes_nested_files_and_pushes_the_kernel(tmp_path):
    calls = []

    def runner(args, **kw):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    platform = nb.KagglePlatform("me", "brewery-tiny", runner=runner, workdir=tmp_path / ".kaggle_kernel")
    platform.available = lambda: True
    job = platform.submit(nb.NOTEBOOK_SCRIPT, {"job.yaml": "x", "data/train.jsonl": "y"}, gpu="T4")
    assert job.id == "me/brewery-tiny" and job.status == "queued"
    workdir = tmp_path / ".kaggle_kernel"
    assert calls == [["kaggle", "kernels", "push", "-p", str(workdir)]]
    assert (workdir / "notebook.ipynb").exists() and (workdir / "kernel-meta.json").exists()
    assert (workdir / "data" / "train.jsonl").read_text(encoding="utf-8") == "y"
    meta = json.loads((workdir / "kernel-meta.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True and meta["id"] == "me/brewery-tiny"


class FakeNotebookPlatform:
    available_flag = True
    instances: list = []

    def __init__(self, owner, slug, workdir=None, **kw):
        self.name = "kaggle"
        self.owner, self.slug = owner, slug
        self.workdir = workdir
        self.submitted = None
        FakeNotebookPlatform.instances.append(self)

    @property
    def kernel_id(self):
        return f"{self.owner}/{self.slug}"

    def available(self):
        return FakeNotebookPlatform.available_flag

    def submit(self, script, files=None, *, gpu="T4", timeout=3600.0):
        self.submitted = (script, files, gpu)
        return nb.NotebookJob(id=self.kernel_id, platform="kaggle", status="queued")

    def poll(self, job):
        job.status = "succeeded"
        return job

    def fetch(self, job, dest):
        job.artifacts = [str(dest) + "/final"]
        return dest

    def terminate(self, job):
        return None


def _nb_args(run_dir, **kw):
    base = dict(run_dir=str(run_dir), owner="me", slug=None, gpu="T4", timeout=30.0, poll_interval=0.0, fetch=None, platform="kaggle")
    base.update(kw)
    return SimpleNamespace(**base)


def test_notebook_cli_submits_and_reports(tmp_path, monkeypatch, capsys):
    from brewery_ai import cli

    run_dir = _staged_run(tmp_path)
    FakeNotebookPlatform.instances = []
    monkeypatch.setattr(nb, "KagglePlatform", FakeNotebookPlatform)
    assert cli._notebook(_nb_args(run_dir, fetch=str(tmp_path / "out"))) == 0
    out = capsys.readouterr().out
    assert "me/tiny-lora" in out and "succeeded" in out
    script, files, gpu = FakeNotebookPlatform.instances[0].submitted
    assert script == nb.NOTEBOOK_SCRIPT and files["job.yaml"].startswith("job_id") and "data/train.jsonl" in files and gpu == "T4"


def test_notebook_cli_refuses_colab_and_missing_runs(tmp_path, capsys):
    from brewery_ai import cli

    assert cli._notebook(_nb_args(_staged_run(tmp_path), platform="colab")) == 2
    assert "Colab has no official headless API" in capsys.readouterr().out
    assert cli._notebook(_nb_args(tmp_path / "nope")) == 1
    assert "not a staged run" in capsys.readouterr().out


def test_notebook_cli_reports_when_kaggle_is_unavailable(tmp_path, monkeypatch, capsys):
    from brewery_ai import cli

    FakeNotebookPlatform.available_flag = False
    try:
        monkeypatch.setattr(nb, "KagglePlatform", FakeNotebookPlatform)
        assert cli._notebook(_nb_args(_staged_run(tmp_path))) == 1
        assert "pip install kaggle" in capsys.readouterr().out
    finally:
        FakeNotebookPlatform.available_flag = True


def test_notebook_cli_is_registered():
    from brewery_ai import cli

    args = cli._parser().parse_args(["notebook", "runs/x", "--owner", "me", "--gpu", "none", "--fetch", "out"])
    assert args.cmd == "notebook" and args.run_dir == "runs/x" and args.owner == "me" and args.gpu == "none" and args.fetch == "out"


def _tool_ctx(project, fake_ui):
    from brewery_ai.agent.tools.base import ToolContext
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    return ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))


def test_submit_notebook_agent_tool(project, fake_ui, tmp_path, monkeypatch):
    from brewery_ai.agent.tools.base import ToolCall, run_tool

    run_dir = _staged_run(tmp_path)
    monkeypatch.setattr(nb, "KagglePlatform", FakeNotebookPlatform)
    ctx = _tool_ctx(project, fake_ui)
    text, err = run_tool(ToolCall("t1", "submit_notebook", {"run_dir": str(run_dir), "owner": "me", "gpu": "T4"}), ctx)
    assert not err, text
    assert "me/tiny-lora" in text and "succeeded" in text


def test_submit_notebook_agent_tool_rejects_a_missing_run(project, fake_ui, tmp_path):
    from brewery_ai.agent.tools.base import ToolCall, run_tool

    ctx = _tool_ctx(project, fake_ui)
    text, err = run_tool(ToolCall("t1", "submit_notebook", {"run_dir": str(tmp_path / "nope"), "owner": "me"}), ctx)
    assert err and "not a staged run" in text


def test_install_commands_name_the_repository_not_pypi():
    from brewery_ai.remote.bootstrap import check_local_worker
    from brewery_ai.remote.notebook import NOTEBOOK_SETUP

    for command in (NOTEBOOK_SETUP, check_local_worker([])["install_command"]):
        assert "brewery-ai[train] @ git+https://github.com/empero-org/brewery-ai.git" in command
