"""Publishing tools: packaging, model cards, and Hugging Face uploads with mocked workers."""

from __future__ import annotations

import json
from types import SimpleNamespace

from brewery_ai.agent.tools import publish
from brewery_ai.agent.tools.base import ToolCall, ToolContext, run_tool
from brewery_ai.models.registry import get_model
from brewery_ai.settings import Settings
from brewery_ai.train.config import build_job


class FakeJobs:
    def __init__(self, result=None):
        self.result = result or {
            "out_dir": "/tmp/export",
            "kind": "adapter",
            "size_gb": 0.01,
            "files": ["adapter_model.safetensors"],
            "license_files": [],
        }
        self.calls = []
        self.puts = []

    def status(self, job_id):
        return {"state": "completed"}

    def put_file(self, job_id, local_file, name):
        self.puts.append((job_id, name))

    def run_worker(self, job_id, args, *, stdin=None, timeout=3600, ok_codes=(0,)):
        self.calls.append((job_id, args, stdin))
        return json.dumps(self.result) + "\n"


def _ctx(project, ui, jobs):
    return ToolContext(project=project, ui=ui, settings=Settings(), backend=SimpleNamespace(label="mock"), jobs=jobs)


def _finished_job(project):
    model = get_model("Qwen/Qwen3-0.6B")
    run_dir = project.runs_dir / "finished-job"
    (run_dir / "data").mkdir(parents=True, exist_ok=True)
    (run_dir / "data" / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]}) + "\n",
        encoding="utf-8",
    )
    job, _ = build_job(model=model, project="publish-test", method="lora", train_path="data/train.jsonl", eval_path=None, num_train=1)
    job.save(run_dir / "job.yaml")
    (run_dir / "results.json").write_text(json.dumps({"metrics": {"train_loss": 0.25}}), encoding="utf-8")
    record = {
        "job_id": job.job_id,
        "run_dir": str(run_dir),
        "state": "completed",
        "base_model": job.base_model,
        "modality": "text",
        "training_set": "train",
    }
    project.state.jobs.append(record)
    project.state.training_sets["train"] = {"num_train": 1, "parts": []}
    project.state.compute.hardware = {"gpus": [{"name": "Test GPU"}]}
    project.save()
    return job, record


def _export(project, job):
    project.state.exports.append({
        "job_id": job.job_id,
        "repo_name": "my-model",
        "repo_id": "me/my-model",
        "kind": "adapter",
        "size_gb": 0.01,
    })
    project.save()


def _login(monkeypatch, role="write"):
    monkeypatch.setattr(publish, "whoami", lambda: {"logged_in": True, "user": "me", "token_role": role})


def test_package_model_writes_card_and_export_record(project, fake_ui, monkeypatch):

    job, _ = _finished_job(project)
    jobs = FakeJobs()
    _login(monkeypatch)
    ctx = _ctx(project, fake_ui, jobs)
    text, err = run_tool(ToolCall("p", "package_model", {"repo_name": "my-model", "description": "A test model."}), ctx)
    assert not err, text
    assert len(project.state.exports) == 1
    readme = project.runs_dir / "finished-job" / "README.md"
    card = readme.read_text(encoding="utf-8")
    assert "# my-model" in card and "Qwen/Qwen3-0.6B" in card and "license: apache-2.0" in card
    assert jobs.puts == [(job.job_id, "README.md")]
    assert jobs.calls and jobs.calls[0][1][:2] == ["export", "."]
    assert project.state.phase == "publish"


def test_package_model_rejects_checkpoint_for_text(project, fake_ui, monkeypatch):
    _finished_job(project)
    jobs = FakeJobs()
    _login(monkeypatch)
    ctx = _ctx(project, fake_ui, jobs)
    text, err = run_tool(ToolCall("p", "package_model", {"repo_name": "my-model", "description": "A test model.", "checkpoint_step": 5}), ctx)
    assert err and "only available for image" in text
    assert project.state.exports == []
    assert jobs.calls == []


def test_package_model_requires_finished_job(project, fake_ui):
    ctx = _ctx(project, fake_ui, FakeJobs())
    text, err = run_tool(ToolCall("p", "package_model", {"description": "A test model."}), ctx)
    assert err and "no finished training job" in text


def test_upload_to_hf_private_by_default(project, fake_ui, monkeypatch):
    job, _ = _finished_job(project)
    _export(project, job)
    jobs = FakeJobs({"url": "https://huggingface.co/me/my-model"})
    _login(monkeypatch)
    monkeypatch.setattr("brewery_ai.data.hub.hf_token", lambda: "token")
    ctx = _ctx(project, fake_ui, jobs)
    text, err = run_tool(ToolCall("u", "upload_to_hf", {"repo_id": "me/my-model"}), ctx)
    assert not err, text
    assert project.state.uploads[-1]["private"] is True
    assert project.state.phase == "done"
    assert "--private" in jobs.calls[0][1]


def test_upload_to_hf_public_ssh_reminder(project, fake_ui, monkeypatch):
    job, _ = _finished_job(project)
    _export(project, job)
    project.state.compute.kind = "ssh"
    project.state.compute.ssh = {"host": "1.2.3.4"}
    project.save()
    jobs = FakeJobs({"url": "https://huggingface.co/me/my-model"})
    _login(monkeypatch)
    monkeypatch.setattr("brewery_ai.data.hub.hf_token", lambda: "token")
    ctx = _ctx(project, fake_ui, jobs)
    text, err = run_tool(ToolCall("u", "upload_to_hf", {"repo_id": "me/my-model", "private": False}), ctx)
    assert not err, text
    assert "--public" in jobs.calls[0][1]
    assert "stop/destroy" in str(text)


def test_upload_to_hf_requires_login(project, fake_ui, monkeypatch):
    job, _ = _finished_job(project)
    _export(project, job)

    monkeypatch.setattr(publish, "whoami", lambda: {"logged_in": False})
    ctx = _ctx(project, fake_ui, FakeJobs())
    text, err = run_tool(ToolCall("u", "upload_to_hf", {"repo_id": "me/my-model"}), ctx)
    assert err and "not logged in" in text


def test_upload_to_hf_rejects_read_only_token(project, fake_ui, monkeypatch):
    job, _ = _finished_job(project)
    _export(project, job)
    _login(monkeypatch, role="read")
    jobs = FakeJobs()
    ctx = _ctx(project, fake_ui, jobs)
    text, err = run_tool(ToolCall("u", "upload_to_hf", {"repo_id": "me/my-model"}), ctx)
    assert err and "read-only" in text
    assert jobs.calls == []


def test_upload_to_hf_requires_package(project, fake_ui):
    ctx = _ctx(project, fake_ui, FakeJobs())
    text, err = run_tool(ToolCall("u", "upload_to_hf", {"repo_id": "me/my-model"}), ctx)
    assert err and "nothing packaged yet" in text
