"""Confirmation gates: denying, duplicating or changing a consequential tool call has no side effects.

Covers the README's "The AI cannot skip these prompts" claim for the rental tool: a denied
call must not reach the provider, a repeated denied call must not either, and a call whose
parameters changed must ask again.
"""

from __future__ import annotations

from types import SimpleNamespace

from brewery_ai.agent.tools.base import ToolCall, ToolContext, run_tool
from brewery_ai.jobs.manager import JobManager
from brewery_ai.settings import Settings


class _Spec:
    host, port, user, key = "1.2.3.4", 22, "u", "/k"
    label = "ssh:1.2.3.4"

    def to_dict(self):
        return {"host": self.host, "port": self.port, "user": self.user, "key": self.key}


class _FakeProvider:
    calls: list[dict] = []

    def __init__(self, *a, **k):
        pass

    def provision(self, **kw):
        _FakeProvider.calls.append(kw)
        return SimpleNamespace(
            instance_id=f"pod-{len(_FakeProvider.calls)}", provider="runpod", hourly_cost=0.3, spot=False, spec=_Spec()
        )

    def terminate_id(self, i):
        pass


def test_rent_gpu_denied_has_no_side_effects(project, fake_ui, monkeypatch):
    _FakeProvider.calls = []
    monkeypatch.setattr("brewery_ai.remote.runpod.RunPodProvider", _FakeProvider)
    monkeypatch.setattr("brewery_ai.hardware.cost.cost_usd", lambda gpu, hours: 0.5)
    fake_ui.confirm_answer = False
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))
    text, err = run_tool(ToolCall("t1", "rent_gpu", {"gpu": "rtx4090", "hours": 1.0, "budget_usd": 1.0}), ctx)
    assert err and "declined" in text.lower()
    assert _FakeProvider.calls == []
    assert not (getattr(project.state, "rentals", None) or [])


def test_duplicate_denied_calls_do_not_provision(project, fake_ui, monkeypatch):
    _FakeProvider.calls = []
    monkeypatch.setattr("brewery_ai.remote.runpod.RunPodProvider", _FakeProvider)
    monkeypatch.setattr("brewery_ai.hardware.cost.cost_usd", lambda gpu, hours: 0.5)
    fake_ui.confirm_answer = False
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))
    for i in range(2):
        text, err = run_tool(ToolCall(f"t{i}", "rent_gpu", {"gpu": "rtx4090", "hours": 1.0, "budget_usd": 1.0}), ctx)
        assert err and "declined" in text.lower()
    assert _FakeProvider.calls == []


def test_changed_parameters_are_confirmed_again(project, fake_ui, monkeypatch):
    _FakeProvider.calls = []
    monkeypatch.setattr("brewery_ai.remote.runpod.RunPodProvider", _FakeProvider)
    monkeypatch.setattr("brewery_ai.hardware.cost.cost_usd", lambda gpu, hours: 0.5)
    prompts: list[str] = []
    answers = [True, False]

    def confirm(question, *, default=False, details=None):
        prompts.append(question)
        return answers.pop(0)

    fake_ui.confirm = confirm
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))
    text, err = run_tool(ToolCall("t1", "rent_gpu", {"gpu": "rtx4090", "hours": 1.0, "budget_usd": 1.0}), ctx)
    assert not err, text
    assert len(_FakeProvider.calls) == 1
    text, err = run_tool(ToolCall("t2", "rent_gpu", {"gpu": "h100", "hours": 1.0, "budget_usd": 2.0}), ctx)
    assert err and "declined" in text.lower()
    assert len(_FakeProvider.calls) == 1
    assert len(prompts) == 2 and "h100" in prompts[1]


def test_upload_to_hf_denied_does_not_upload(project, fake_ui, monkeypatch):
    # source-level guard: the confirmation happens before any hub call in upload_to_hf
    from brewery_ai.agent.tools import publish

    called: list[tuple] = []
    monkeypatch.setattr(publish, "whoami", lambda: {"logged_in": True, "user": "u", "token_role": "write"})
    monkeypatch.setattr(publish, "check_repo_name", lambda repo, info: [])
    monkeypatch.setattr(publish, "get_model", lambda mid: SimpleNamespace(license=SimpleNamespace(name="Apache", noncommercial=False)))
    monkeypatch.setattr(project, "job", lambda jid: {"run_dir": str(project.root)}, raising=False)
    monkeypatch.setattr("brewery_ai.train.config.TrainJob.load", lambda p: SimpleNamespace(base_model="x/y"))

    def fake_activity(*a, **k):
        called.append(a)
        raise AssertionError("must not reach the upload")

    monkeypatch.setattr(fake_ui, "activity", fake_activity)
    project.state.exports.append({"job_id": "j1", "repo_id": "u/name", "repo_name": "name", "kind": "adapter", "size_gb": 0.1})
    fake_ui.confirm_answer = False
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))
    text, err = run_tool(ToolCall("t1", "upload_to_hf", {"repo_id": "u/name"}), ctx)
    assert err and "declined" in text.lower()
    assert called == []


def test_install_local_packages_denied_does_not_run_pip(project, fake_ui, monkeypatch):
    import subprocess

    ran: list = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: ran.append(a) or (_ for _ in ()).throw(AssertionError("pip must not run")))
    fake_ui.confirm_answer = False
    project.state.base_model = "Qwen/Qwen3-0.6B"
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))
    text, err = run_tool(ToolCall("t1", "install_local_training_packages", {}), ctx)
    assert err and "declined" in text.lower()
    assert ran == []


def test_synthetic_data_denied_does_not_ack_terms(project, fake_ui, monkeypatch):
    fake_ui.confirm_answer = False
    project.state.synthetic_terms_ack = False
    ctx = ToolContext(project=project, ui=fake_ui, settings=SimpleNamespace(), backend=SimpleNamespace(label="mock"), jobs=JobManager(project))
    text, err = run_tool(ToolCall("t1", "generate_synthetic_data", {"name": "s", "mode": "create", "brief": "x", "count": 1}), ctx)
    assert err and "declined" in text.lower()
    assert project.state.synthetic_terms_ack is False


def test_start_training_denied_does_not_stage_or_launch(project, fake_ui, monkeypatch):
    from types import SimpleNamespace as NS

    from brewery_ai.agent.tools import training as training_mod
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    model = get_model("Qwen/Qwen3-0.6B")
    job, _ = build_job(model=model, project="t", method="lora", train_path="data/train.jsonl", eval_path=None, num_train=4)
    project.state.drafts[job.job_id] = job.model_dump(mode="json")
    project.state.compute.kind = "local"
    project.state.compute.prepared = True
    staged: list = []
    launched: list = []

    monkeypatch.setattr(training_mod, "gpu_runtime_error", lambda hw: None)
    monkeypatch.setattr(training_mod, "validate_job", lambda j, i: ([], []))
    monkeypatch.setattr("brewery_ai.remote.bootstrap.check_local_worker", lambda needed: {"missing": []})
    monkeypatch.setattr("brewery_ai.remote.bootstrap.worker_requirements", lambda info, m: [])
    monkeypatch.setattr(training_mod, "_requirements_for", lambda info, jobs: [])
    fake_ui.confirm_answer = False
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=NS(), jobs=NS(stage=lambda *a, **k: staged.append(a), launch_chain=lambda *a, **k: launched.append(a)))
    ctx.cache = {}
    text, err = run_tool(ToolCall("t1", "start_training", {"job_ids": [job.job_id]}), ctx)
    assert err and "declined" in text.lower()
    assert staged == [] and launched == []
    assert job.job_id in project.state.drafts


def test_text_protocol_denied_tool_call_has_no_side_effects(project, fake_ui, monkeypatch):
    from brewery_ai.backends.openai_backend import _calls_from_text

    _FakeProvider.calls = []
    monkeypatch.setattr("brewery_ai.remote.runpod.RunPodProvider", _FakeProvider)
    monkeypatch.setattr("brewery_ai.hardware.cost.cost_usd", lambda gpu, hours: 0.5)
    text = '<tool_call>{"name":"rent_gpu","arguments":{"gpu":"rtx4090","hours":1.0,"budget_usd":1.0}}</tool_call>'
    calls, remaining = _calls_from_text(text)
    assert len(calls) == 1 and calls[0].name == "rent_gpu"
    assert "rent_gpu" not in remaining
    fake_ui.confirm_answer = False
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))
    result, err = run_tool(calls[0], ctx)
    assert err and "declined" in result.lower()
    assert _FakeProvider.calls == []


def test_canary_credential_not_written_to_project_or_logs(project, fake_ui, monkeypatch, caplog):
    canary = "hf_CANARY_NEVER_WRITE_THIS_1234567890"
    monkeypatch.setenv("HF_TOKEN", canary)
    _FakeProvider.calls = []
    monkeypatch.setattr("brewery_ai.remote.runpod.RunPodProvider", _FakeProvider)
    monkeypatch.setattr("brewery_ai.hardware.cost.cost_usd", lambda gpu, hours: 0.5)
    fake_ui.confirm_answer = False
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(label="mock"), jobs=JobManager(project))
    run_tool(ToolCall("t1", "rent_gpu", {"gpu": "rtx4090", "hours": 1.0, "budget_usd": 1.0}), ctx)
    project.save()
    for path in project.root.rglob("*"):
        if path.is_file():
            assert canary not in path.read_text(encoding="utf-8", errors="ignore")
    assert canary not in caplog.text
