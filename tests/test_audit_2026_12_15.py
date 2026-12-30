  
"""Regression tests for the 2026-12-15 audit fixes."""
  
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_code_verifier_cleans_its_scratch_dir_and_captures_large_output(tmp_path, monkeypatch):  
    import tempfile

    from brewery_ai import verifiers as V
  
    scratch = tmp_path / "scratch"  
    scratch.mkdir()  
    made = []  
    real_mkdtemp = tempfile.mkdtemp  
  
    def mkdtemp(*a, **k):  
        d = real_mkdtemp(*a, dir=str(scratch), **k)  
        made.append(Path(d))  
        return d  
  
    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)  
    n = 50000  
    prog = "open('junk.txt', 'w').write('x')\nfor _ in range(50000): print(5)"  
    v = V.CodeExecutionVerifier(tests=[{"stdin": "", "expected": " ".join(["5"] * n)}], timeout=60.0, max_stdout_mb=4)  
    assert v.verify("q", prog) == 1.0  # output beyond a pipe buffer is captured in full  
    assert made and all(not p.exists() for p in made)  # and the scratch dir is removed  
  
  
def test_recipe_names_cannot_escape_the_recipes_dir(project, tmp_path):  
    from brewery_ai import recipe as R
  
    bad = tmp_path / "bad.yaml"  
    bad.write_text("name: ../../evil\nbase_model: Qwen/Qwen3-0.6B\n", encoding="utf-8")  
    with pytest.raises(ValueError):  
        R.import_recipe(project, bad)  
    with pytest.raises(ValueError):  
        R.load_recipe(project, "../../evil")  
    with pytest.raises(ValueError):  
        R.Recipe.from_dict({"name": "../x", "base_model": "m"})  
    assert not (project.root / "evil.yaml").exists()  
    assert R.save_recipe(project, R.Recipe(name="ok-name", base_model="m")).parent == R.recipes_dir(project)  
  
  
def test_dpo_and_grpo_settings_have_lower_bounds():  
    from pydantic import ValidationError

    from brewery_ai.train.config import DPOSettings, GrpoSettings
  
    with pytest.raises(ValidationError):  
        DPOSettings(beta=0.0)  
    with pytest.raises(ValidationError):  
        DPOSettings(beta=-0.1)  
    with pytest.raises(ValidationError):  
        GrpoSettings(max_samples=0)  
    with pytest.raises(ValidationError):  
        GrpoSettings(rollouts=0)  
    assert DPOSettings().beta == 0.1 and GrpoSettings().max_samples == 10000  
  
  
def test_image_estimate_keeps_the_encoder_floor_without_gradient_checkpointing():  
    from brewery_ai.hardware.estimate import TrainShape, estimate_image_memory, estimate_memory
    from brewery_ai.models.registry import find_model
  
    m = find_model("stabilityai/stable-diffusion-xl-base-1.0")  
    on = estimate_image_memory(m, TrainShape("lora", seq_len=512, micro_batch=1, gradient_checkpointing=True))  
    off = estimate_memory(m, TrainShape("lora", seq_len=512, micro_batch=1, gradient_checkpointing=False))  
    assert on.floor_gb > 0  
    assert off.total_gb >= on.floor_gb  # the no-gc rescale must not drop the pre-caching peak  
  
  
def test_autobatch_probe_ignores_collator_only_keys():  
    from brewery_ai.train.autobatch import MODEL_INPUT_KEYS
  
    assert {"input_ids", "attention_mask", "labels"} <= set(MODEL_INPUT_KEYS)  
    assert "ref_chosen_logps" not in MODEL_INPUT_KEYS and "kto_labels" not in MODEL_INPUT_KEYS  



def test_rental_budget_helpers_track_wall_clock_spend():
    from brewery_ai.remote import rental

    rec = {"state": "running", "started_at": 1000.0, "hourly_cost": 2.0, "budget_usd": 4.0}
    assert rental.elapsed_hours(rec, now=1000.0 + 3600.0) == pytest.approx(1.0)
    assert rental.spent_usd(rec, now=1000.0 + 3600.0) == pytest.approx(2.0)
    assert not rental.budget_reached(rec, now=1000.0 + 3600.0)
    assert rental.budget_reached(rec, now=1000.0 + 2 * 3600.0)
    rec["state"] = "terminated"
    assert rental.elapsed_hours(rec, now=10_000.0 + 3600.0) == 0.0
    assert not rental.budget_reached(rec, now=10_000.0 + 3600.0)


def test_enforce_rental_budget_terminates_only_over_budget_rentals():
    from brewery_ai.remote.rental import enforce_rental_budget

    ended = []

    class Prov:
        def terminate_id(self, instance_id):
            ended.append(instance_id)

    class Proj:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "over", "state": "running", "started_at": 100.0, "hourly_cost": 1.0, "budget_usd": 1.0},
                {"instance_id": "under", "state": "running", "started_at": 9000.0, "hourly_cost": 1.0, "budget_usd": 100.0},
                {"instance_id": "done", "state": "terminated", "started_at": 1.0, "hourly_cost": 1.0, "budget_usd": 0.1},
                {"instance_id": "legacy", "state": "running", "hourly_cost": 1.0, "budget_usd": None},
            ])

        def save(self):
            self.saves += 1

    proj = Proj()
    msgs = []
    assert enforce_rental_budget(proj, provider=Prov(), now=10_000.0, on_event=msgs.append) == ["over"]
    assert ended == ["over"] and proj.saves == 1
    rec = proj.state.rentals[0]
    assert rec["state"] == "terminated" and rec["stop_reason"] == "budget" and rec["terminated_at"]
    assert proj.state.rentals[1]["state"] == "running"
    assert proj.state.rentals[3]["state"] == "running"  # explicitly unmetered: no cap to enforce
    assert any("budget reached" in m for m in msgs)


def test_enforce_rental_budget_reports_a_failed_termination_and_keeps_retrying():
    from brewery_ai.remote.rental import enforce_rental_budget

    class BadProv:
        def terminate_id(self, instance_id):
            raise RuntimeError("api down")

    class Proj:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[{"instance_id": "p1", "state": "running", "started_at": 100.0, "hourly_cost": 1.0, "budget_usd": 1.0}])

        def save(self):
            self.saves += 1

    proj = Proj()
    msgs = []
    assert enforce_rental_budget(proj, provider=BadProv(), now=10_000.0, on_event=msgs.append) == []
    assert proj.state.rentals[0]["state"] == "running" and proj.saves == 1
    assert "terminating it failed" in proj.state.rentals[0]["budget_error"]
    assert any("terminating it failed" in m for m in msgs)


def test_rental_target_accrues_wall_clock_time_against_the_cap():
    from brewery_ai.remote.rental import RentalInstance, RentalTarget
    from brewery_ai.remote.sshutil import SSHSpec

    class SSH:
        def run(self, *a, **k):
            raise AssertionError("must not run")

    inst = RentalInstance(provider="fake", instance_id="i-1", spec=SSHSpec(host="h", user="u", port=22, key="/k"), hourly_cost=0.5)
    t = RentalTarget(inst, object(), budget_usd=1.0, ssh=SSH(), started_at=1000.0)
    assert t.elapsed_hours(now=1000.0 + 3600.0) == pytest.approx(1.0)
    assert t.accrue_elapsed(now=1000.0 + 3600.0) == pytest.approx(0.5)
    assert t.accrue_elapsed(now=1000.0 + 3600.0) == pytest.approx(0.5)  # one clock reading, billed once
    assert t.accrue_elapsed(now=1000.0 + 3 * 3600.0) == pytest.approx(1.5)
    assert t.to_dict()["started_at"] == 1000.0 and t.to_dict()["spent_usd"] == pytest.approx(1.5)


def test_ci_matrix_lists_every_test_file():
    root = Path(__file__).resolve().parents[1]
    ci = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    listed = set(re.findall(r"tests/test_[a-z0-9_]+\.py", ci))
    actual = {"tests/" + p.name for p in (root / "tests").glob("test_*.py")}
    # Either the CI names every file explicitly, or it runs the whole suite in one step.
    runs_whole_suite = re.search(r"pytest\s+tests\s+-m", ci) is not None
    assert runs_whole_suite or actual - listed == set()


def test_no_placeholder_leftovers_in_sources_or_docs():  
    root = Path(__file__).resolve().parents[1]  
    tokens = tuple('@' + name + '@' for name in ('DQ', 'GT', 'LT', 'PIPE', 'AMP', 'CARET', 'BS', 'PCT'))  
    bad = []  
    for p in list((root / "src").rglob("*.py")) + list((root / "docs").rglob("*.md")):  
        text = p.read_text(encoding="utf-8")  
        bad += [f"{p.relative_to(root)}: {t}" for t in tokens if t in text]  
    assert bad == []  


def test_pid_alive_treats_a_vanished_process_as_dead(monkeypatch):  
    import psutil

    from brewery_ai.train.status import pid_alive
  
    class Proc:  
        def status(self):  
            return psutil.STATUS_RUNNING  
  
        def environ(self):  
            raise ProcessLookupError(3, "no such process")  
  
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)  
    monkeypatch.setattr(psutil, "Process", lambda pid: Proc())  
    assert pid_alive(1234, "job-1") is False  
