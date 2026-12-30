"""Tests for the brew loop (loop.py): state, guardrails, resumability, and the orchestrator."""

from __future__ import annotations

import json

from brewery_ai import loop as L


def _steps(gates, *, approve=True, hours=1.0, synth=2, record=None):
    """A LoopSteps whose evals return ``gates`` (list of (pass_rate, gate)) in order, recording calls."""
    rec = record if record is not None else {}
    calls = rec.setdefault("calls", {k: [] for k in ("eval", "classify", "fixup", "build", "propose", "estimate", "start", "watch", "approve")})
    idx = {"e": 0, "d": 0, "s": 0}

    def run_eval(job_id, suite_name, baseline):
        calls["eval"].append((job_id, suite_name, baseline))
        pass_rate, gate = gates[min(idx["e"], len(gates) - 1)]
        idx["e"] += 1
        return {"gate": gate, "pass_rate": pass_rate}

    return L.LoopSteps(
        run_eval=run_eval,
        classify=lambda job_id: (calls["classify"].append(job_id), {"categories": ["format", "repetition"]})[1],
        generate_fixup=lambda job_id, dataset, categories: (calls["fixup"].append((job_id, dataset, list(categories))), synth)[1],
        build_set=lambda dataset: calls["build"].append(dataset),
        propose_stage=lambda objective, init_from: (calls["propose"].append((objective, init_from)), idx.__setitem__("d", idx["d"] + 1), f"draft{idx['d']}")[-1],
        estimate_hours=lambda draft: (calls["estimate"].append(draft), hours)[1],
        start_stage=lambda draft: (calls["start"].append(draft), idx.__setitem__("s", idx["s"] + 1), f"stage{idx['s']}")[-1],
        watch=lambda job_id: calls["watch"].append(job_id) or {"state": "completed"},
        approve=lambda iteration: (calls["approve"].append(iteration), approve)[1],
    )


# -- state --------------------------------------------------------------------


def test_state_roundtrip():
    s = L.LoopState(base_job_id="j1", suite_name="suite", caps={"max_iterations": 2})
    s2 = L.LoopState.from_dict(s.to_dict())
    assert s2.base_job_id == "j1" and s2.suite_name == "suite"
    assert s2.caps["max_iterations"] == 2
    assert s2.caps["max_gpu_hours"] == L.DEFAULT_CAPS["max_gpu_hours"]  # defaults merged in
    assert s2.status == "running" and s2.iteration == 0


def test_save_load_and_corrupt(project):
    s = L.LoopState(base_job_id="j1")
    s.save(project)
    assert L.LoopState.load(project).base_job_id == "j1"
    L.LoopState.path(project).write_text("{not json", encoding="utf-8")
    assert L.LoopState.load(project) is None


def test_get_or_create(project):
    s = L.get_or_create(project, "base1", suite_name="suite", caps={"max_iterations": 2})
    assert s.base_job_id == "base1" and s.caps["max_iterations"] == 2
    resumed = L.get_or_create(project, "base1")  # still running -> resumed from disk
    assert resumed.base_job_id == "base1" and resumed.caps["max_iterations"] == 2
    other = L.get_or_create(project, "other")
    assert other.base_job_id == "other"


# -- guardrails ---------------------------------------------------------------


def test_should_continue_caps():
    ok, _ = L.should_continue(L.LoopState(base_job_id="j", caps={"max_iterations": 2, "max_gpu_hours": 5.0, "max_synthetic": 10}))
    assert ok
    cases = [
        ({"iteration": 5}, "max_iterations"),
        ({"gpu_hours_used": 5.0}, "GPU-hour"),
        ({"synthetic_examples": 10}, "synthetic"),
        ({"status": "passed"}, "passed"),
    ]
    for overrides, needle in cases:
        s = L.LoopState(base_job_id="j", caps={"max_iterations": 5, "max_gpu_hours": 5.0, "max_synthetic": 10}, **overrides)
        ok, reason = L.should_continue(s)
        assert not ok and needle in reason, (overrides, reason)


def test_record_iteration_passed_and_capped():
    s = L.LoopState(base_job_id="j1", caps={"max_iterations": 3})
    L.record_iteration(s, job_id="j1", gate=True, pass_rate=0.9, categories=["format"])
    assert s.status == "passed" and s.iteration == 1 and s.gate_history[0]["gate"] is True

    s2 = L.LoopState(base_job_id="j1", caps={"max_iterations": 1})
    L.record_iteration(s2, job_id="j1", gate=False, pass_rate=0.3)
    assert s2.status == "capped" and s2.iteration == 1

    s3 = L.LoopState(base_job_id="j1", caps={"max_iterations": 5})
    L.record_iteration(s3, job_id="j1", gate=False, pass_rate=0.3)
    assert s3.status == "running" and s3.iteration == 1


# -- the orchestrator ---------------------------------------------------------


def test_run_loop_passes_first_iteration(project):
    s = L.LoopState(base_job_id="j1", suite_name="suite")
    rec: dict = {}
    L.run_loop(project, s, _steps([(0.95, True)], record=rec))
    assert s.status == "passed" and s.iteration == 1
    assert len(rec["calls"]["eval"]) == 1
    assert rec["calls"]["fixup"] == [] and rec["calls"]["approve"] == []


def test_run_loop_declined(project):
    s = L.LoopState(base_job_id="j1", suite_name="suite")
    rec: dict = {}
    L.run_loop(project, s, _steps([(0.4, False)], approve=False, record=rec))
    assert s.status == "declined" and s.iteration == 1
    assert rec["calls"]["fixup"] == []  # declined before any fix-up work


def test_run_loop_fixup_then_pass(project):
    s = L.LoopState(base_job_id="j1", suite_name="suite", caps={"max_iterations": 3, "max_gpu_hours": 10.0, "max_synthetic": 50})
    rec: dict = {}
    L.run_loop(project, s, _steps([(0.4, False), (0.9, True)], hours=2.0, synth=5, record=rec))
    assert s.status == "passed" and s.iteration == 2
    assert rec["calls"]["fixup"] == [("j1", "fixup_1", ["format", "repetition"])]
    assert rec["calls"]["propose"] == [("sft", "j1")]
    assert rec["calls"]["start"] == ["draft1"] and rec["calls"]["watch"] == ["stage1"]
    assert s.synthetic_examples == 5 and s.gpu_hours_used == 2.0
    assert s.current_job_id == "stage1" and s.stage_job_ids == ["j1", "stage1"]


def test_run_loop_iteration_cap(project):
    s = L.LoopState(base_job_id="j1", suite_name="suite", caps={"max_iterations": 2, "max_gpu_hours": 100.0, "max_synthetic": 1000})
    rec: dict = {}
    L.run_loop(project, s, _steps([(0.3, False)], hours=1.0, synth=1, record=rec))
    assert s.status == "capped" and s.iteration == 2
    assert len(rec["calls"]["eval"]) == 2
    assert len(rec["calls"]["fixup"]) == 1  # the second failure hits the cap before another fix-up


def test_run_loop_gpu_budget_stops_before_starting(project):
    s = L.LoopState(base_job_id="j1", suite_name="suite", caps={"max_iterations": 5, "max_gpu_hours": 1.5, "max_synthetic": 100})
    rec: dict = {}
    L.run_loop(project, s, _steps([(0.3, False)], hours=2.0, record=rec))  # next stage needs 2.0 > 1.5 left
    assert s.status == "capped"
    assert rec["calls"]["start"] == []  # never started a stage that would blow the budget
    assert s.gpu_hours_used == 0.0


def test_run_loop_resumes_from_saved_state(project):
    # first run: one failed iteration, then a fix-up stage is trained; stop there
    s = L.LoopState(base_job_id="j1", suite_name="suite", caps={"max_iterations": 3, "max_gpu_hours": 100.0, "max_synthetic": 100})
    rec: dict = {}
    L.run_loop(project, s, _steps([(0.9, True)], record=rec))  # passes immediately
    assert s.status == "passed"

    # a fresh loop that fails once then passes, persisted across a "restart"
    s2 = L.LoopState(base_job_id="j2", suite_name="suite", caps={"max_iterations": 3, "max_gpu_hours": 100.0, "max_synthetic": 100})
    s2.save(project)
    reloaded = L.LoopState.load(project)
    assert reloaded.base_job_id == "j2" and reloaded.iteration == 0
    L.run_loop(project, reloaded, _steps([(0.3, False), (0.95, True)], hours=1.0, record=rec))
    assert reloaded.status == "passed" and reloaded.iteration == 2
    # the saved file reflects the finished loop
    assert L.LoopState.load(project).status == "passed"


# -- the run_brew_loop tool wiring --------------------------------------------


def test_run_brew_loop_registered():
    import brewery_ai.agent.tools  # noqa: F401  (populates REGISTRY)
    from brewery_ai.agent.phases import tools_for_phase
    from brewery_ai.agent.tools.base import REGISTRY

    assert "run_brew_loop" in REGISTRY
    assert "run_brew_loop" in tools_for_phase("evaluate")
    # suite_name is the only required argument; the loop needs a consistent eval suite
    assert REGISTRY["run_brew_loop"].parameters.get("required") == ["suite_name"]


def test_run_brew_loop_no_base_job(project, fake_ui):
    import brewery_ai.agent.tools  # noqa: F401
    from brewery_ai.agent.tools.base import ToolContext, run_tool
    from brewery_ai.backends.base import ToolCall
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=None, jobs=JobManager(project))
    text, err = run_tool(ToolCall("x", "run_brew_loop", {"suite_name": "suite"}), ctx)
    assert err and "no finished stage" in text


def test_run_brew_loop_level_gating(project, fake_ui):
    import brewery_ai.agent.tools  # noqa: F401
    from brewery_ai.agent.tools.base import ToolContext, run_tool, specs
    from brewery_ai.backends.base import ToolCall
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    def ctx_at(level):
        project.state.level = level
        return ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=None, jobs=JobManager(project))

    # beginner and hobbyist are gated out of the autonomous loop
    for level in ("beginner", "hobbyist"):
        text, err = run_tool(ToolCall("x", "run_brew_loop", {"suite_name": "s"}), ctx_at(level))
        assert err and "only available at these levels" in text, (level, text)
    # builder and expert pass the gate (then fail on no finished stage, not on level)
    for level in ("builder", "expert"):
        text, err = run_tool(ToolCall("y", "run_brew_loop", {"suite_name": "s"}), ctx_at(level))
        assert err and "no finished stage" in text, (level, text)

    # the level-scoped tool listing hides run_brew_loop from beginners but keeps diagnostics
    all_names = {t.name for t in specs()}
    beginner = {t.name for t in specs(level="beginner")}
    builder = {t.name for t in specs(level="builder")}
    assert "run_brew_loop" in all_names and "run_brew_loop" in builder and "run_brew_loop" not in beginner
    for diagnostic in ("classify_failures", "run_eval", "judge_eval", "generate_fixup_data", "propose_next_stage"):
        assert diagnostic in beginner, diagnostic


# -- propose_next_stage (P2.4) ------------------------------------------------


def test_plan_next_stage():
    p = L.plan_next_stage(gate_passed=True, categories=["format"])
    assert p["needs_fixup"] is False and p["objective"] is None and "passed" in p["rationale"]

    p = L.plan_next_stage(gate_passed=False, categories=["format", "repetition"])
    assert p["needs_fixup"] is True and p["objective"] == "sft" and p["categories"] == ["format", "repetition"]
    assert "format" in p["rationale"] and "repetition" in p["rationale"]

    # unknown categories are filtered; nothing recognisable -> no fix-up
    assert L.plan_next_stage(gate_passed=False, categories=["nonsense", "quality"])["categories"] == ["quality"]
    p = L.plan_next_stage(gate_passed=False, categories=["nonsense"])
    assert p["needs_fixup"] is False and "no recognised" in p["rationale"]
    assert L.plan_next_stage(gate_passed=False, categories=None)["needs_fixup"] is False


def test_propose_next_stage_registered():
    import brewery_ai.agent.tools  # noqa: F401
    from brewery_ai.agent.phases import tools_for_phase
    from brewery_ai.agent.tools.base import REGISTRY

    assert "propose_next_stage" in REGISTRY
    assert "propose_next_stage" in tools_for_phase("evaluate")
    assert REGISTRY["propose_next_stage"].parameters.get("required") == ["job_id"]


def test_propose_next_stage_no_eval(project, fake_ui):
    import brewery_ai.agent.tools  # noqa: F401
    from brewery_ai.agent.tools.base import ToolContext, run_tool
    from brewery_ai.backends.base import ToolCall
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    run_dir = project.runs_dir / "pjob"
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(json.dumps({"state": "completed"}))
    project.state.jobs.append({"job_id": "pjob", "state": "completed", "run_dir": str(run_dir), "modality": "text", "objective": "sft", "method": "lora"})
    project.save()
    ctx = ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=None, jobs=JobManager(project))
    text, err = run_tool(ToolCall("x", "propose_next_stage", {"job_id": "pjob"}), ctx)
    assert err and "no eval for pjob" in text


# -- loop dashboard (P2.5) ----------------------------------------------------


def test_loop_dashboard_empty():
    d = L.loop_dashboard(L.LoopState(base_job_id="j0"))
    assert d["status"] == "running" and d["iteration"] == 0 and d["history"] == []
    assert d["spend"] == {"synthetic_examples": 0, "gpu_hours_used": 0.0}


def test_loop_dashboard_after_fixup(project):
    s = L.LoopState(base_job_id="j1", suite_name="suite", caps={"max_iterations": 3, "max_gpu_hours": 10.0, "max_synthetic": 50})
    rec: dict = {}
    L.run_loop(project, s, _steps([(0.4, False), (0.9, True)], hours=2.0, synth=5, record=rec))
    d = L.loop_dashboard(s)
    assert d["status"] == "passed" and d["iteration"] == 2
    assert d["spend"] == {"synthetic_examples": 5, "gpu_hours_used": 2.0}
    assert d["base_job_id"] == "j1" and d["current_job_id"] == "stage1"
    assert len(d["history"]) == 2
    # the failed iteration carries the fix-up's data/time delta; the passing one does not
    assert d["history"][0]["gate"] == "fail" and d["history"][0]["synth_added"] == 5 and d["history"][0]["gpu_hours"] == 2.0
    assert d["history"][0]["next_job_id"] == "stage1"
    assert d["history"][1]["gate"] == "pass" and d["history"][1]["synth_added"] == 0