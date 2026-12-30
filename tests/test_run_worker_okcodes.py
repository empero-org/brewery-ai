"""run_worker's ok_codes whitelist.

`brewery eval run` exits 2 when the eval gate fails, and the run_eval tool still needs the summary
the worker printed - before ok_codes existed, every failed gate raised RuntimeError inside the
brew loop's first do_run_eval (found by the real laptop loop run).
"""

import pytest

from brewery_ai.jobs.manager import JobManager
from brewery_ai.project import Project


def _job_record(project, tmp_path) -> str:
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    project.state.jobs.append({"job_id": "j1", "run_dir": str(run_dir), "target_spec": {"kind": "local"}})
    return "j1"


def test_exit_2_raises_by_default(tmp_path):
    project = Project.create(tmp_path / "p")
    job_id = _job_record(project, tmp_path)
    # `brewery etf` with no subcommand prints the usage line and exits 2
    with pytest.raises(RuntimeError, match="failed on"):
        JobManager(project).run_worker(job_id, ["etf"], timeout=60)


def test_exit_2_allowed_with_ok_codes(tmp_path):
    project = Project.create(tmp_path / "p")
    job_id = _job_record(project, tmp_path)
    out = JobManager(project).run_worker(job_id, ["etf"], timeout=60, ok_codes=(0, 2))
    assert "usage: brewery etf" in out


def test_other_errors_still_raise_with_ok_codes(tmp_path):
    project = Project.create(tmp_path / "p")
    job_id = _job_record(project, tmp_path)
    # a missing file makes `etf validate` die with an uncaught error (exit 1)
    with pytest.raises(RuntimeError):
        JobManager(project).run_worker(job_id, ["etf", "validate", "no_such_file.jsonl"], timeout=60, ok_codes=(0, 2))