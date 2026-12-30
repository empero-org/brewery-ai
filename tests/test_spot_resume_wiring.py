"""Spot-resume wiring: persisted retries, record folding, preempted_jobs, the CLI retry command and the agent tool."""

from __future__ import annotations

from types import SimpleNamespace

from brewery_ai.jobs.manager import JobManager


def _stage(project, job_id, *, state="crashed", ckpt="checkpoint-100", retries=0):
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    job, _ = build_job(model=get_model("Qwen/Qwen3-8B"), project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=100, vram_gb=80.0)
    job.job_id = job_id
    run_dir = project.runs_dir / job_id
    if ckpt:
        checkpoint = run_dir / "checkpoints" / ckpt
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / "trainer_state.json").write_text('{"global_step": 100}', encoding="utf-8")
        import torch
        from safetensors.torch import save_file

        save_file({"weight": torch.zeros(1)}, str(checkpoint / "adapter_model.safetensors"))
        torch.save({"state": {}, "param_groups": [{}]}, checkpoint / "optimizer.pt")
        torch.save({}, checkpoint / "scheduler.pt")
        torch.save({"python": [], "torch": torch.zeros(1, dtype=torch.uint8)}, checkpoint / "rng_state.pth")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
    job.save(run_dir / "job.yaml")
    record = {"job_id": job_id, "state": state, "run_dir": str(run_dir), "modality": "text", "objective": "sft", "method": "lora", "retries": retries}
    project.state.jobs.append(record)
    project.save()
    return record


def test_resume_preempted_persists_retries_and_folds_the_record(project, monkeypatch):
    _stage(project, "j1")
    mgr = JobManager(project)
    states = iter(["crashed", "completed"])
    monkeypatch.setattr(mgr, "status", lambda job_id=None, **kw: {"state": next(states)})

    def fake_launch(jobs, **kw):
        record = {"job_id": jobs[0].job_id, "state": "queued", "pid": 4242, "log": "new.log", "run_dir": str(project.runs_dir / jobs[0].job_id)}
        project.state.jobs.append(record)
        return [record]

    monkeypatch.setattr(mgr, "launch_chain", fake_launch)
    assert mgr.resume_preempted("j1", max_retries=3) == 1
    records = [r for r in project.state.jobs if r["job_id"] == "j1"]
    assert len(records) == 1
    assert records[0]["pid"] == 4242 and records[0]["retries"] == 1
    assert project.job("j1")["pid"] == 4242


def test_resume_preempted_cap_survives_a_second_call(project, monkeypatch):
    _stage(project, "j2")
    mgr = JobManager(project)
    monkeypatch.setattr(mgr, "status", lambda job_id=None, **kw: {"state": "crashed"})
    relaunched = []
    monkeypatch.setattr(mgr, "launch_chain", lambda jobs, **kw: relaunched.append(jobs[0].job_id) or [])
    assert mgr.resume_preempted("j2", max_retries=1) == 1
    assert mgr.resume_preempted("j2", max_retries=1) == 0
    assert len(relaunched) == 1


def test_preempted_jobs_lists_only_resumable_crashed_jobs(project, monkeypatch):
    mgr = JobManager(project)
    monkeypatch.setattr(mgr, "status", lambda job_id=None, **kw: {"state": project.job(job_id)["state"]})
    _stage(project, "crashed-ckpt")
    _stage(project, "crashed-empty", ckpt=None)
    _stage(project, "done-ckpt", state="completed")
    _stage(project, "capped", retries=3)
    assert [r["job_id"] for r in mgr.preempted_jobs(max_retries=3)] == ["crashed-ckpt"]



def test_has_checkpoint_checks_the_remote_run_dir_for_ssh_jobs(project, monkeypatch):
    from brewery_ai.remote.target import RunResult, SSHTarget

    mgr = JobManager(project)
    record = {
        "job_id": "r1",
        "state": "crashed",
        "target_spec": {"kind": "ssh", "host": "gpu.example", "user": "me", "port": 22},
        "remote_run_dir": "/root/brewery/runs/r1",
        "run_dir": str(project.runs_dir / "r1"),
    }
    seen = {}

    def fake_run(self, cmd, *, timeout=None, input=None):
        seen["cmd"] = cmd
        return RunResult(0, "yes" + chr(10), "")

    monkeypatch.setattr(SSHTarget, "run", fake_run)
    assert mgr.has_checkpoint(record) is True
    assert "/root/brewery/runs/r1/checkpoints" in seen["cmd"]
    assert "trainer_state.json" in seen["cmd"]
    monkeypatch.setattr(SSHTarget, "run", lambda self, cmd, *, timeout=None, input=None: RunResult(0, "", ""))
    assert mgr.has_checkpoint(record) is False


def test_retry_cli_resumes_preempted_jobs(project, monkeypatch, capsys):
    from brewery_ai import cli

    _stage(project, "j3")
    calls = []

    def fake_preempted(self, *, max_retries=3):
        return [self.project.job("j3")]

    def fake_resume(self, job_id, *, max_retries=3, on_event=None):
        calls.append((job_id, max_retries))
        if on_event:
            on_event(f"resumed {job_id} from its checkpoint after preemption (1/2)")
        return 1

    monkeypatch.setattr(JobManager, "preempted_jobs", fake_preempted)
    monkeypatch.setattr(JobManager, "resume_preempted", fake_resume)
    args = SimpleNamespace(project=str(project.root), job=None, max_retries=2)
    assert cli._retry(args) == 0
    assert calls == [("j3", 2)]
    assert "resumed j3 from its checkpoint" in capsys.readouterr().out


def test_retry_cli_reports_when_nothing_to_resume(project, monkeypatch, capsys):
    from brewery_ai import cli

    monkeypatch.setattr(JobManager, "preempted_jobs", lambda self, *, max_retries=3: [])
    args = SimpleNamespace(project=str(project.root), job=None, max_retries=3)
    assert cli._retry(args) == 0
    assert "no crashed or stopped job with a checkpoint" in capsys.readouterr().out


def test_retry_cli_reports_an_unknown_job(project, capsys):
    from brewery_ai import cli

    args = SimpleNamespace(project=str(project.root), job="nope", max_retries=3)
    assert cli._retry(args) == 1
    assert "unknown job nope" in capsys.readouterr().out


def test_retry_cli_is_registered():
    from brewery_ai import cli

    args = cli._parser().parse_args(["retry", "abc", "--max-retries", "5"])
    assert args.cmd == "retry" and args.job == "abc" and args.max_retries == 5


def test_retry_preempted_agent_tool(project, fake_ui, monkeypatch):
    from brewery_ai.agent.tools.base import ToolCall, ToolContext, run_tool
    from brewery_ai.settings import Settings

    _stage(project, "j4")
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))
    monkeypatch.setattr(JobManager, "preempted_jobs", lambda self, *, max_retries=3: [self.project.job("j4")])
    calls = []

    def fake_resume(self, job_id, *, max_retries=3, on_event=None):
        calls.append((job_id, max_retries))
        if on_event:
            on_event(f"resumed {job_id} (1/3)")
        return 1

    monkeypatch.setattr(JobManager, "resume_preempted", fake_resume)
    text, err = run_tool(ToolCall("t1", "retry_preempted", {"max_retries": 3}), ctx)
    assert not err, text
    assert calls == [("j4", 3)]
    assert "j4" in text and "resumed j4 (1/3)" in text


def test_status_reports_a_relaunched_worker_as_queued(project, monkeypatch):
    import json as _json
    from pathlib import Path

    from brewery_ai.jobs import manager as manager_mod

    record = _stage(project, "j4", state="stopped")
    (Path(record["run_dir"]) / "status.json").write_text(_json.dumps({"state": "stopped"}), encoding="utf-8")
    mgr = JobManager(project)
    monkeypatch.setattr(manager_mod, "_pid_alive", lambda pid, token=None: True)
    assert mgr.status("j4")["state"] == "queued"  # the relaunched worker has not written status.json yet
    monkeypatch.setattr(manager_mod, "_pid_alive", lambda pid, token=None: False)
    assert mgr.status("j4")["state"] == "stopped"
