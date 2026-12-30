"""The loop persists its resume point before watching a stage.

A crash between starting a fix-up stage and watching it must not make the resumed loop
re-evaluate the base job (found by the real laptop brew-loop run, task 83).
"""

import pytest

from brewery_ai import loop as L  # type: ignore[attr-defined]


class _FakeProject:
    def __init__(self, tmp_path):
        self.session_dir = str(tmp_path)


class _FakeSteps:
    """Duck-typed LoopSteps: eval always fails, one fix-up stage, then watch explodes."""

    def __init__(self):
        self.evaluated: list[str] = []

    def run_eval(self, job_id, suite_name, baseline):
        self.evaluated.append(job_id)
        return {"gate": False, "pass_rate": 0.0}

    def classify(self, job_id):
        return {"categories": {"format": 1}}

    def generate_fixup(self, job_id, dataset, categories):
        return 4

    def build_set(self, dataset):
        pass

    def propose_stage(self, objective, init_from):
        return "draft-1"

    def estimate_hours(self, draft):
        return 0.1

    def start_stage(self, draft):
        return "fixup-1"

    def approve(self, iteration):
        return True

    def watch(self, job_id):
        raise RuntimeError("harness exploded while watching")


def test_resume_point_saved_before_watch(tmp_path):
    project = _FakeProject(tmp_path)
    state = L.LoopState(base_job_id="base-1", suite_name="s", caps={"max_iterations": 3, "max_gpu_hours": 5.0, "max_synthetic": 50})
    state.save(project)
    with pytest.raises(RuntimeError):
        L.run_loop(project, state, _FakeSteps())
    reloaded = L.LoopState.load(project)
    assert reloaded is not None and reloaded.status == "running"
    assert reloaded.current_job_id == "fixup-1"  # NOT base-1: the crash happened after the start
    assert reloaded.gate_history[-1]["next_job_id"] == "fixup-1"
    assert reloaded.synthetic_examples == 4

    # a resumed loop evaluates the fix-up stage first
    steps2 = _FakeSteps()
    with pytest.raises(RuntimeError):
        L.run_loop(project, reloaded, steps2)
    assert steps2.evaluated[0] == "fixup-1"