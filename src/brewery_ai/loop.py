"""The brew loop: a capped, resumable train -> eval -> classify -> fix-up -> chain orchestrator.

The loop is control-plane *state*: it decides whether to run another iteration and what the
next stage should attack, while the existing tools (``start_training``, ``watch_training``,
``run_eval``, ``classify_failures``, ``generate_fixup_data``, ``propose_training_config``)
do the actual work. :func:`run_loop` is pure with respect to those tools - it takes a
:class:`LoopSteps` bundle of callables - so the sequencing, the guardrails and the resume
behaviour are unit-testable without a GPU.

:class:`LoopState` is persisted to the project's ``.brewery/`` folder after every iteration,
so a loop survives the REPL closing and can be resumed between any two iterations.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOOP_FILE = "loop_state.json"

# Sensible guardrail defaults; the agent (and the user) tighten them per loop.
DEFAULT_CAPS: dict[str, Any] = {"max_iterations": 3, "max_gpu_hours": 6.0, "max_synthetic": 200}

# running | passed | capped | declined | failed
TERMINAL_STATUS = ("passed", "capped", "declined", "failed")


@dataclass
class LoopState:
    base_job_id: str
    suite_name: str | None = None
    rubric: str | None = None
    caps: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CAPS))
    iteration: int = 0  # iterations completed so far
    stage_job_ids: list[str] = field(default_factory=list)  # one entry per evaluated stage
    gate_history: list[dict[str, Any]] = field(default_factory=list)
    synthetic_examples: int = 0  # fix-up examples spent (capped)
    gpu_hours_used: float = 0.0  # training hours spent (capped)
    status: str = "running"
    current_job_id: str | None = None  # the stage to evaluate next (resume point)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_job_id": self.base_job_id,
            "suite_name": self.suite_name,
            "rubric": self.rubric,
            "caps": self.caps,
            "iteration": self.iteration,
            "stage_job_ids": self.stage_job_ids,
            "gate_history": self.gate_history,
            "synthetic_examples": self.synthetic_examples,
            "gpu_hours_used": self.gpu_hours_used,
            "status": self.status,
            "current_job_id": self.current_job_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LoopState:
        return cls(
            base_job_id=d["base_job_id"],
            suite_name=d.get("suite_name"),
            rubric=d.get("rubric"),
            caps={**DEFAULT_CAPS, **(d.get("caps") or {})},
            iteration=int(d.get("iteration") or 0),
            stage_job_ids=list(d.get("stage_job_ids") or []),
            gate_history=list(d.get("gate_history") or []),
            synthetic_examples=int(d.get("synthetic_examples") or 0),
            gpu_hours_used=float(d.get("gpu_hours_used") or 0.0),
            status=d.get("status") or "running",
            current_job_id=d.get("current_job_id"),
        )

    # -- persistence ---------------------------------------------------------

    @staticmethod
    def path(project: Any) -> Path:
        return Path(project.session_dir) / LOOP_FILE

    def save(self, project: Any) -> Path:
        path = self.path(project)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, project: Any) -> LoopState | None:
        path = cls.path(project)
        if not path.exists():
            return None
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            return None


def get_or_create(project: Any, base_job_id: str, *, suite_name: str | None = None, rubric: str | None = None, caps: dict[str, Any] | None = None) -> LoopState:
    """Resume the saved loop for ``base_job_id`` when it is still running, else start a new one."""
    existing = LoopState.load(project)
    if existing and existing.status == "running" and existing.base_job_id == base_job_id:
        return existing
    state = LoopState(base_job_id=base_job_id, suite_name=suite_name, rubric=rubric, caps={**DEFAULT_CAPS, **(caps or {})})
    state.save(project)
    return state


def should_continue(state: LoopState) -> tuple[bool, str]:
    """The guardrails: may another iteration run, and why (not)?"""
    if state.status != "running":
        return False, f"the loop is {state.status}"
    max_iter = int(state.caps.get("max_iterations", DEFAULT_CAPS["max_iterations"]))
    if state.iteration >= max_iter:
        return False, f"reached the max_iterations cap ({max_iter})"
    max_hours = float(state.caps.get("max_gpu_hours", DEFAULT_CAPS["max_gpu_hours"]))
    if state.gpu_hours_used >= max_hours:
        return False, f"GPU-hour budget exhausted ({state.gpu_hours_used:.1f}/{max_hours:g})"
    max_synth = int(state.caps.get("max_synthetic", DEFAULT_CAPS["max_synthetic"]))
    if state.synthetic_examples >= max_synth:
        return False, f"synthetic-data cap reached ({state.synthetic_examples}/{max_synth})"
    return True, "continue"


def record_iteration(state: LoopState, *, job_id: str, gate: bool, pass_rate: float, categories: list[str] | None = None) -> LoopState:
    """Append one evaluated stage's outcome, advance the iteration, and update the status."""
    state.stage_job_ids.append(job_id)
    state.gate_history.append({"iteration": state.iteration, "job_id": job_id, "gate": bool(gate), "pass_rate": pass_rate, "categories": list(categories or []), "synth_added": 0, "gpu_hours": 0.0})
    state.current_job_id = job_id
    if gate:
        state.status = "passed"
    state.iteration += 1
    if state.status == "running" and not should_continue(state)[0]:
        state.status = "capped"
    return state


# Categories a targeted SFT fix-up stage can attack (mirrors eval.FAILURE_CATEGORIES).
FIXUP_CATEGORIES = ("format", "instruction", "truncation", "repetition", "length_drift", "quality", "other")


def plan_next_stage(gate_passed: bool, categories: list[str] | None = None) -> dict[str, Any]:
    """Decide the loop's next stage from the eval gate + failure categories (pure).

    Gate passed -> the model is done (no stage). Otherwise a targeted SFT fix-up stage
    attacking the observed categories; memory/time/cost are estimated up front by the
    caller's ``propose_training_config`` (Brewery's guardrails, not guesswork).
    """
    if gate_passed:
        return {"objective": None, "needs_fixup": False, "categories": [], "rationale": "the eval gate passed - the model is done; no further stage needed"}
    cats = [c for c in (categories or []) if c in FIXUP_CATEGORIES]
    if not cats:
        return {"objective": "sft", "needs_fixup": False, "categories": [], "rationale": "the gate failed but no recognised failure categories were found - re-run eval with a richer suite (or judge_eval) before chaining another stage"}
    return {"objective": "sft", "needs_fixup": True, "categories": cats, "rationale": "targeted SFT fix-up stage attacking: " + ", ".join(cats)}


@dataclass
class LoopSteps:
    """The side-effecting half of a loop iteration, injected so :func:`run_loop` stays testable.

    Every callable takes/returns plain data; the production bundle (built by the
    ``run_brew_loop`` tool) wires these to the real agent tools, tests wire them to fakes.
    """

    run_eval: Callable[[str, str | None, str | None], dict[str, Any]]  # (job_id, suite_name, baseline_job_id) -> summary
    classify: Callable[[str], dict[str, Any]]  # (job_id) -> cluster report
    generate_fixup: Callable[[str, str, list[str]], int]  # (job_id, dataset_name, categories) -> examples added
    build_set: Callable[[str], None]  # (dataset_name) -> a training set ready to chain
    propose_stage: Callable[[str, str], str]  # (objective, init_from_job_id) -> draft job_id
    estimate_hours: Callable[[str], float]  # (draft_job_id) -> estimated GPU hours
    start_stage: Callable[[str], str]  # (draft_job_id) -> started job_id
    watch: Callable[[str], dict[str, Any]]  # (job_id) -> final status
    approve: Callable[[int], bool] = lambda _iteration: True  # (iteration) -> the user allows another pass


def run_loop(project: Any, state: LoopState, steps: LoopSteps, log: Callable[[str], None] | None = None) -> LoopState:
    """Run iterations until the gate passes, a cap is hit, or the user declines. Resumable.

    Each iteration evaluates ``current_job_id`` (or ``base_job_id`` on the first pass), records
    the gate, and - when it fails and the guardrails allow another pass and the user approves -
    classifies the failures, generates targeted fix-up data, and chains a new stage from it.
    State is saved after every step, so this can be stopped and resumed between iterations.
    """
    say = log or (lambda _m: None)
    while True:
        cont, reason = should_continue(state)
        if not cont:
            say(f"loop {state.status}: {reason}")
            break
        job = state.current_job_id or state.base_job_id
        state.current_job_id = job
        say(f"iteration {state.iteration + 1}: evaluating {job}")
        summary = steps.run_eval(job, state.suite_name, state.stage_job_ids[-1] if state.stage_job_ids else None)
        gate = bool(summary.get("gate"))
        categories = list((steps.classify(job) or {}).get("categories") or {})
        record_iteration(state, job_id=job, gate=gate, pass_rate=float(summary.get("pass_rate") or 0.0), categories=categories)
        state.save(project)
        if gate:
            say(f"gate passed (pass_rate {summary.get('pass_rate')}) - the model is done")
            break
        if not should_continue(state)[0]:
            say("stopping: a cap was reached")
            state.save(project)
            break
        if not steps.approve(state.iteration):
            state.status = "declined"
            state.save(project)
            say("the user declined another iteration")
            break
        # a fix-up iteration: targeted data, then chain a new stage from this one
        dataset = f"fixup_{state.iteration}"
        added = steps.generate_fixup(job, dataset, categories)
        state.synthetic_examples += added
        steps.build_set(dataset)
        draft = steps.propose_stage("sft", job)
        est = steps.estimate_hours(draft)
        max_hours = float(state.caps.get("max_gpu_hours", DEFAULT_CAPS["max_gpu_hours"]))
        if state.gate_history:  # tie this iteration's data/time delta to the eval that motivated it
            state.gate_history[-1]["synth_added"] = added
        if state.gpu_hours_used + est > max_hours:
            say(f"the next stage would blow the GPU-hour budget ({state.gpu_hours_used:.1f}+{est:.1f} > {max_hours:g})")
            state.status = "capped"
            state.save(project)
            break
        new_job = steps.start_stage(draft)
        state.current_job_id = new_job
        state.gpu_hours_used += est
        if state.gate_history:
            state.gate_history[-1]["gpu_hours"] = est
            state.gate_history[-1]["next_job_id"] = new_job
        state.save(project)  # crash-safe: a resumed loop watches THIS stage, not the base again
        say(f"iteration {state.iteration}: training fix-up stage {new_job}")
        steps.watch(new_job)
        state.save(project)
    return state


def loop_dashboard(state: LoopState) -> dict[str, Any]:
    """A display-ready view of the loop for the REPL dashboard: status, caps, spend, and
    per-iteration eval scores with the data/time delta each fix-up added."""
    return {
        "status": state.status,
        "iteration": state.iteration,
        "base_job_id": state.base_job_id,
        "current_job_id": state.current_job_id,
        "caps": state.caps,
        "spend": {"synthetic_examples": state.synthetic_examples, "gpu_hours_used": round(state.gpu_hours_used, 2)},
        "history": [
            {
                "iteration": h.get("iteration"),
                "job_id": h.get("job_id"),
                "gate": "pass" if h.get("gate") else "fail",
                "pass_rate": h.get("pass_rate"),
                "categories": h.get("categories") or [],
                "synth_added": h.get("synth_added", 0),
                "gpu_hours": h.get("gpu_hours", 0.0),
                "next_job_id": h.get("next_job_id"),
            }
            for h in state.gate_history
        ],
    }