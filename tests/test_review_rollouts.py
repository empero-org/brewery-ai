"""P3.6: review_rollouts spot-check tool for GRPO runs (reward-hacking guard)."""

from __future__ import annotations

import json


def _ctx(project, ui, backend=None):
    from brewery_ai.agent.tools.base import ToolContext
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    return ToolContext(project=project, ui=ui, settings=Settings(), backend=backend, jobs=JobManager(project))


def _stage(project, job_id, rows, state="running"):
    run_dir = project.runs_dir / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if rows is not None:
        (run_dir / "rollouts.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    project.state.jobs.append({"job_id": job_id, "state": state, "run_dir": str(run_dir), "modality": "text", "objective": "grpo", "method": "lora"})
    project.save()
    return run_dir


def test_review_rollouts_registered():
    import brewery_ai.agent.tools  # noqa: F401
    from brewery_ai.agent.phases import tools_for_phase
    from brewery_ai.agent.tools.base import REGISTRY

    assert "review_rollouts" in REGISTRY and "review_rollouts" in tools_for_phase("evaluate")


def test_review_rollouts_shows_top_rewards(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    rows = [{"step": i + 1, "prompt": f"p{i}", "completion": f"c{i}", "reward": float(i)} for i in range(5)]
    _stage(project, "grpojob", rows)
    ctx = _ctx(project, fake_ui)
    text, err = run_tool(ToolCall("x", "review_rollouts", {"job_id": "grpojob", "sample": 2}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["shown"] == 2 and out["looks_ok"] is True  # FakeUI confirms by default
    assert out["rewards"] == [4.0, 3.0]  # highest-reward rollouts first (where hacking shows)
    assert out["note"] is None


def test_review_rollouts_flags_when_declined(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    fake_ui.confirm_answer = False  # the user says these top answers look wrong
    _stage(project, "grpo2", [{"step": 1, "prompt": "p", "completion": "c", "reward": 1.0}])
    ctx = _ctx(project, fake_ui)
    text, err = run_tool(ToolCall("x", "review_rollouts", {"job_id": "grpo2"}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["looks_ok"] is False and out["note"]


def test_review_rollouts_needs_a_log(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    _stage(project, "nogrpo", None)  # no rollouts.jsonl
    ctx = _ctx(project, fake_ui)
    text, err = run_tool(ToolCall("x", "review_rollouts", {"job_id": "nogrpo"}), ctx)
    assert err and "rollouts.jsonl" in text