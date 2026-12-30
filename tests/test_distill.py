"""P4.1: the distill tool (a teacher answers prompts -> an SFT-ready dataset)."""

from __future__ import annotations

import json

from brewery_ai.etf.io import iter_records


class FakeTeacher:
    provider = "fake"
    label = "teacher-model"

    def __init__(self):
        self.calls = 0

    def complete(self, system, prompt, **kw):
        self.calls += 1
        return f"answer to: {prompt}"


def _ctx(project, ui, backend):
    from brewery_ai.agent.tools.base import ToolContext
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    return ToolContext(project=project, ui=ui, settings=Settings(), backend=backend, jobs=JobManager(project))


def test_distill_registered_in_data_phase():
    import brewery_ai.agent.tools  # noqa: F401
    from brewery_ai.agent.phases import tools_for_phase
    from brewery_ai.agent.tools.base import REGISTRY

    assert "distill" in REGISTRY and "distill" in tools_for_phase("data")


def test_distill_from_prompts(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    project.state.synthetic_terms_ack = True  # skip the one-time consent
    project.save()
    teacher = FakeTeacher()
    ctx = _ctx(project, fake_ui, teacher)
    text, err = run_tool(ToolCall("x", "distill", {"name": "distilled", "prompts": ["q1", "q2"]}), ctx)
    assert not err, text
    out = json.loads(text)
    assert out["dataset"] == "distilled" and out["added"] == 2 and teacher.calls == 2
    assert "distilled" in project.state.datasets
    recs = list(iter_records(project.data_dir / "distilled.jsonl"))
    assert recs[0]["messages"][0]["role"] == "user" and recs[0]["messages"][0]["content"] == "q1"
    assert recs[0]["messages"][1]["role"] == "assistant" and recs[0]["messages"][1]["content"] == "answer to: q1"


def test_prompt_from_record():
    from brewery_ai.agent.tools.datasets import _prompt_from_record

    assert _prompt_from_record({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}) == "c"
    assert _prompt_from_record({"prompt": "x"}) == "x"
    assert _prompt_from_record({"messages": []}) == ""


def test_distill_requires_prompts(project, fake_ui):
    from brewery_ai.agent.tools.base import run_tool
    from brewery_ai.backends.base import ToolCall

    project.state.synthetic_terms_ack = True
    ctx = _ctx(project, fake_ui, FakeTeacher())
    text, err = run_tool(ToolCall("x", "distill", {"name": "empty"}), ctx)
    assert err and "prompts" in text