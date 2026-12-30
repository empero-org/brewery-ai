"""M7: a status whose writer died is reported as stale, not as still training."""

import json
import os

from brewery_ai.train.status import read_status


def _write(run_dir, **fields):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "status.json").write_text(json.dumps(fields), encoding="utf-8")


def test_live_pid_keeps_the_state(tmp_path):
    _write(tmp_path, state="training", pid=os.getpid())
    assert read_status(tmp_path)["state"] == "training"


def test_dead_pid_becomes_stale(tmp_path):
    _write(tmp_path, state="training", pid=999_999_999)
    data = read_status(tmp_path)
    assert data["state"] == "stale"
    assert data["stale"] is True


def test_finished_states_are_not_marked_stale(tmp_path):
    _write(tmp_path, state="completed", pid=999_999_999)
    assert read_status(tmp_path)["state"] == "completed"
    _write(tmp_path, state="failed", pid=999_999_999)
    assert read_status(tmp_path)["state"] == "failed"


def test_missing_pid_is_stale(tmp_path):
    _write(tmp_path, state="queued")
    assert read_status(tmp_path)["state"] == "stale"


def test_unreadable_status_is_none(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "status.json").write_text("{not json", encoding="utf-8")
    assert read_status(tmp_path) is None 
 
def test_token_mismatch_is_stale(tmp_path):  
    # a live pid that is a different Brewery process (no matching BREWERY_JOB_ID) is not this job  
    _write(tmp_path, state='training', pid=os.getpid(), job_token='some-other-job')  
    assert read_status(tmp_path)['state'] == 'stale'  
 
 
def test_matching_token_keeps_the_state(tmp_path, monkeypatch):  
    monkeypatch.setenv('BREWERY_JOB_ID', 'job-123')  
    _write(tmp_path, state='training', pid=os.getpid(), job_token='job-123')  
    assert read_status(tmp_path)['state'] == 'training'  
 
 
def test_pid_without_a_token_still_uses_the_plain_check(tmp_path):  
    _write(tmp_path, state='training', pid=os.getpid())  
    assert read_status(tmp_path)['state'] == 'training'  
 
 
def test_replace_with_retry_survives_a_sharing_violation(tmp_path, monkeypatch):
    from brewery_ai.train import status as S
    src = tmp_path / 'a.tmp'
    dst = tmp_path / 'a.json'
    src.write_text('new', encoding='utf-8')
    dst.write_text('old', encoding='utf-8')
    calls = []
    real = os.replace
    def flaky(a, b):
        calls.append(1)
        if len(calls) == 1 or len(calls) == 2:
            raise PermissionError(13, 'sharing violation')
        return real(a, b)
    monkeypatch.setattr(S.os, 'replace', flaky)
    S._replace_with_retry(src, dst)
    assert dst.read_text(encoding='utf-8') == 'new' and len(calls) == 3


def test_replace_with_retry_gives_up(tmp_path, monkeypatch):
    import pytest

    from brewery_ai.train import status as S
    src = tmp_path / 'b.tmp'
    src.write_text('x', encoding='utf-8')
    monkeypatch.setattr(S.os, 'replace', lambda a, b: (_ for _ in ()).throw(PermissionError('nope')))
    with pytest.raises(PermissionError):
        S._replace_with_retry(src, tmp_path / 'b.json', attempts=3, delay=0)


def test_loading_model_and_saving_are_stale_when_the_worker_died(tmp_path):
    for state in ("loading_model", "saving"):
        _write(tmp_path, state=state, pid=999_999_999)
        data = read_status(tmp_path)
        assert data["state"] == "stale"
        assert data["stale"] is True
        assert data["error_kind"] == "crashed"
        assert "retry" in data["hint"].lower()


def test_status_records_why_a_dead_worker_is_gone(project):
    import json

    from brewery_ai.jobs.manager import JobManager

    run_dir = project.runs_dir / "job-dead"
    run_dir.mkdir(parents=True)
    (run_dir / "job.yaml").write_text("job_id: job-dead\n", encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"state": "training", "pid": 999_999_999}), encoding="utf-8")
    project.state.jobs.append({"job_id": "job-dead", "state": "training", "run_dir": str(run_dir), "modality": "text", "objective": "sft", "method": "lora"})
    project.save()

    st = JobManager(project).status("job-dead")
    assert st["state"] == "crashed"
    assert st["error_kind"] == "crashed" and "retry" in st["hint"].lower()
    saved = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert saved["state"] == "crashed" and saved["error"]
