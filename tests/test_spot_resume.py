"""P5.4: spot/preemptible checkpoint-and-resume retry."""

from __future__ import annotations

from brewery_ai.jobs.manager import JobManager, should_retry_preempted
from brewery_ai.models.registry import get_model
from brewery_ai.train.config import build_job


def _stage_crashed_job(project, ckpt="checkpoint-100"):
    m = get_model("Qwen/Qwen3-8B")
    job, _ = build_job(model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=100, vram_gb=80.0)
    run_dir = project.runs_dir / job.job_id
    if ckpt:
        checkpoint = run_dir / "checkpoints" / ckpt
        checkpoint.mkdir(parents=True)
        # A real Trainer checkpoint has a completion marker and readable weights.
        step = ckpt.rsplit("-", 1)[-1]
        (checkpoint / "trainer_state.json").write_text(f'{{"global_step": {step}}}', encoding="utf-8")
        import torch
        from safetensors.torch import save_file

        save_file({"weight": torch.zeros(1)}, str(checkpoint / "adapter_model.safetensors"))
        torch.save({"state": {}, "param_groups": [{}]}, checkpoint / "optimizer.pt")
        torch.save({}, checkpoint / "scheduler.pt")
        torch.save({"python": [], "torch": torch.zeros(1, dtype=torch.uint8)}, checkpoint / "rng_state.pth")
    else:
        run_dir.mkdir(parents=True)
    job.save(run_dir / "job.yaml")
    project.state.jobs.append({"job_id": job.job_id, "state": "crashed", "run_dir": str(run_dir), "modality": "text", "objective": "sft", "method": "lora"})
    project.save()
    return job


def test_should_retry_preempted():
    assert should_retry_preempted("crashed", True, 0, 3)
    assert not should_retry_preempted("crashed", False, 0, 3)  # nothing to resume from
    assert not should_retry_preempted("completed", True, 0, 3)  # clean finish
    assert not should_retry_preempted("running", True, 0, 3)  # still alive
    assert not should_retry_preempted("crashed", True, 3, 3)  # cap reached
    assert should_retry_preempted("stopped", True, 0, 3)  # stopped by the user, checkpoint kept
    assert not should_retry_preempted("stopped", False, 0, 3)  # nothing to resume from


def test_resume_preempted_relaunches_from_checkpoint(project, monkeypatch):
    job = _stage_crashed_job(project)
    mgr = JobManager(project)
    states = iter(["crashed", "completed"])
    monkeypatch.setattr(mgr, "status", lambda job_id=None, **kw: {"state": next(states)})
    relaunched, events = [], []
    monkeypatch.setattr(mgr, "launch_chain", lambda jobs, **kw: relaunched.append((jobs[0].job_id, kw.get("resume"))) or [])
    n = mgr.resume_preempted(job.job_id, max_retries=3, on_event=events.append)
    assert n == 1
    assert relaunched == [(job.job_id, True)]  # relaunched with resume
    assert events and "preemption" in events[0]


def test_resume_preempted_stops_at_cap(project, monkeypatch):
    job = _stage_crashed_job(project, ckpt="checkpoint-50")
    mgr = JobManager(project)
    monkeypatch.setattr(mgr, "status", lambda job_id=None, **kw: {"state": "crashed"})  # never recovers
    relaunched = []
    monkeypatch.setattr(mgr, "launch_chain", lambda jobs, **kw: relaunched.append(jobs[0].job_id) or [])
    assert mgr.resume_preempted(job.job_id, max_retries=2) == 2
    assert len(relaunched) == 2


def test_resume_preempted_without_checkpoint_does_nothing(project, monkeypatch):
    job = _stage_crashed_job(project, ckpt=None)
    mgr = JobManager(project)
    monkeypatch.setattr(mgr, "status", lambda job_id=None, **kw: {"state": "crashed"})
    relaunched = []
    monkeypatch.setattr(mgr, "launch_chain", lambda jobs, **kw: relaunched.append(jobs[0].job_id) or [])
    assert mgr.resume_preempted(job.job_id, max_retries=3) == 0
    assert relaunched == []


def test_latest_checkpoint_ignores_an_incomplete_newer_directory(tmp_path):
    from brewery_ai.train.runner import latest_checkpoint

    complete = tmp_path / "checkpoints" / "checkpoint-10"
    complete.mkdir(parents=True)
    (complete / "trainer_state.json").write_text('{"global_step": 10}', encoding="utf-8")
    import torch
    from safetensors.torch import save_file

    save_file({"weight": torch.zeros(1)}, str(complete / "model.safetensors"))
    incomplete = tmp_path / "checkpoints" / "checkpoint-20"
    incomplete.mkdir(parents=True)
    (incomplete / "README.md").write_text("save interrupted", encoding="utf-8")

    assert latest_checkpoint(tmp_path) == str(complete)

    (incomplete / "trainer_state.json").write_text('{"global_step": 20}', encoding="utf-8")
    # A marker without weights is still incomplete; adding real weights makes it usable.
    assert latest_checkpoint(tmp_path) == str(complete)
    save_file({"weight": torch.zeros(1)}, str(incomplete / "model.safetensors"))
    assert latest_checkpoint(tmp_path) == str(incomplete)


def test_latest_checkpoint_skips_a_truncated_adapter(tmp_path):
    import torch
    from safetensors.torch import save_file

    from brewery_ai.train.runner import latest_checkpoint

    good = tmp_path / "checkpoints" / "checkpoint-10"
    good.mkdir(parents=True)
    (good / "trainer_state.json").write_text('{"global_step": 10}', encoding="utf-8")
    save_file({"a": torch.zeros(4)}, str(good / "adapter_model.safetensors"))

    bad = tmp_path / "checkpoints" / "checkpoint-20"
    bad.mkdir(parents=True)
    (bad / "trainer_state.json").write_text('{"global_step": 20}', encoding="utf-8")
    save_file({"a": torch.zeros(1000)}, str(bad / "adapter_model.safetensors"))
    data = (bad / "adapter_model.safetensors").read_bytes()
    (bad / "adapter_model.safetensors").write_bytes(data[: len(data) // 2])

    assert latest_checkpoint(tmp_path) == str(good)
