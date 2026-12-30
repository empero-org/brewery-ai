"""Project state locking and merge-on-save: two Brewery processes no longer lose updates."""

from __future__ import annotations

import subprocess
import sys
import threading

import pytest

from brewery_ai.paths import FileLock, project_lock
from brewery_ai.project import Project, merge_state


def test_two_sessions_keep_each_others_fields(tmp_path):
    a = Project.create(tmp_path / "p", name="brew")
    b = Project.load(a.root)  # a second session opens the same project
    a.state.goal = "write pirate recipes"
    a.save()
    b.state.level = "expert"  # b only changes the level
    b.save()
    fresh = Project.load(a.root)
    assert fresh.state.goal == "write pirate recipes"  # a goal survived b save
    assert fresh.state.level == "expert"


def test_concurrent_job_appends_are_both_kept(tmp_path):
    a = Project.create(tmp_path / "p")
    b = Project.load(a.root)
    a.state.jobs.append({"job_id": "job-a"})
    b.state.jobs.append({"job_id": "job-b"})
    a.save()
    b.save()
    ids = [j["job_id"] for j in Project.load(a.root).state.jobs]
    assert sorted(ids) == ["job-a", "job-b"]  # neither session lost its new job


def test_update_to_one_job_and_append_to_another_merge(tmp_path):
    a = Project.create(tmp_path / "p")
    a.state.jobs.append({"job_id": "old", "state": "queued"})
    a.save()
    b = Project.load(a.root)
    a.state.jobs[0]["state"] = "completed"  # a updates the old job
    b.state.jobs.append({"job_id": "new", "state": "queued"})  # b launches a new one
    a.save()
    b.save()
    jobs = {j["job_id"]: j for j in Project.load(a.root).state.jobs}
    assert set(jobs) == {"old", "new"}
    assert jobs["old"]["state"] == "completed"


def test_merge_state_ours_wins_when_both_changed_a_scalar():
    base = {"goal": "a", "level": None}
    mine = {"goal": "mine", "level": None}
    disk = {"goal": "theirs", "level": "expert"}
    out = merge_state(base, mine, disk)
    assert out["goal"] == "mine" and out["level"] == "expert"


def test_lock_is_reentrant_in_one_thread(tmp_path):
    lock = FileLock(tmp_path / "l.lock")
    with lock:
        with lock:  # same thread: allowed
            pass
    with project_lock(tmp_path):
        with project_lock(tmp_path):
            pass


def test_lock_excludes_another_thread(tmp_path):
    lock = FileLock(tmp_path / "l.lock", timeout=0.2)
    held = threading.Event()
    release = threading.Event()
    def holder():
        with lock:
            held.set()
            release.wait(5)
    t = threading.Thread(target=holder)
    t.start()
    assert held.wait(5)
    with pytest.raises(TimeoutError):
        lock.acquire()
    release.set()
    t.join(5)
    lock.acquire()  # free again once the holder released
    lock.release()


def test_lock_excludes_another_process(tmp_path):
    lock_path = tmp_path / "l.lock"
    child = tmp_path / "child.py"
    child.write_text(
        "import sys" + chr(10)
        + "from brewery_ai.paths import FileLock" + chr(10)
        + "try:" + chr(10)
        + "    FileLock(sys.argv[1], timeout=0.3).acquire()" + chr(10)
        + "    print(chr(102) + chr(114) + chr(101) + chr(101))" + chr(10)
        + "except TimeoutError:" + chr(10)
        + "    print(chr(108) + chr(111) + chr(99) + chr(107) + chr(101) + chr(100))" + chr(10),
        encoding="utf-8",
    )
    with FileLock(lock_path):
        out = subprocess.run([sys.executable, str(child), str(lock_path)], capture_output=True, text=True, timeout=30)
        assert out.stdout.strip() == "locked", out.stderr
    out = subprocess.run([sys.executable, str(child), str(lock_path)], capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "free", out.stderr
