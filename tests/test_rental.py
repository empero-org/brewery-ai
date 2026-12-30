"""P5.3: rental target - budget guard, SSH delegation, teardown (fake provider + fake SSH).

The provider API calls (RunPod/Vast provisioning) need a real account; the budget guard,
delegation and teardown are unit-tested here.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from brewery_ai.remote.rental import RentalBudgetExceeded, RentalInstance, RentalTarget, watch_rentals
from brewery_ai.remote.sshutil import SSHSpec
from brewery_ai.remote.target import RunResult


class FakeSSH:
    def __init__(self):
        self.calls = []

    def run(self, cmd, *, timeout=600, input=None):
        self.calls.append(("run", cmd))
        return RunResult(0, "ok", "")

    def stream(self, cmd, on_line, *, input=None):
        self.calls.append(("stream", cmd))
        on_line("line")
        return 0

    def put(self, local, remote):
        self.calls.append(("put", remote))

    def get(self, remote, local):
        self.calls.append(("get", remote))

    def test(self):
        return RunResult(0, "rental-ok", "")


class FakeProvider:
    name = "fake"

    def __init__(self):
        self.terminated = []

    def terminate(self, instance):
        self.terminated.append(instance.instance_id)


def _instance():
    return RentalInstance(provider="fake", instance_id="i-123", spec=SSHSpec(host="1.2.3.4"), hourly_cost=0.5, spot=True)


def test_rental_delegates_to_ssh():
    ssh, prov = FakeSSH(), FakeProvider()
    t = RentalTarget(_instance(), prov, budget_usd=10.0, ssh=ssh)
    assert t.run("echo hi").ok
    t.put("a", "/b")
    t.get("/c", "d")
    t.stream("x", lambda line: None)
    assert t.test().stdout == "rental-ok"
    assert ("run", "echo hi") in ssh.calls and ("put", "/b") in ssh.calls and ("get", "/c") in ssh.calls
    assert t.label == "rental:fake:i-123"


def test_rental_budget_blocks_at_cap():
    provider = FakeProvider()
    t = RentalTarget(_instance(), provider, budget_usd=1.0, ssh=FakeSSH())
    assert t.accrue(2.0) == pytest.approx(1.0)  # 2h * $0.5 == the $1 cap
    with pytest.raises(RentalBudgetExceeded):
        t.run("echo hi")
    assert provider.terminated == ["i-123"]


def test_rental_under_budget_allows_runs():
    ssh = FakeSSH()
    t = RentalTarget(_instance(), FakeProvider(), budget_usd=10.0, ssh=ssh)
    t.accrue(1.0)  # $0.5, well under the cap
    assert t.run("echo hi").ok


def test_rental_teardown():
    prov = FakeProvider()
    RentalTarget(_instance(), prov, budget_usd=10.0, ssh=FakeSSH()).teardown()
    assert prov.terminated == ["i-123"]


def test_rental_to_dict_flattens_ssh_spec():
    t = RentalTarget(_instance(), FakeProvider(), budget_usd=5.0, ssh=FakeSSH())
    d = t.to_dict()
    assert d["kind"] == "rental" and d["provider"] == "fake" and d["instance_id"] == "i-123" and d["spot"] is True
    assert d["budget_usd"] == 5.0 and d["host"] == "1.2.3.4"


def test_watch_rentals_terminates_at_cap_and_stops_when_none_remain():
    ended_ids: list[str] = []

    class Prov:
        def terminate_id(self, instance_id):
            ended_ids.append(instance_id)

    class Proj:
        def __init__(self):
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "over", "state": "running", "started_at": 100.0, "hourly_cost": 1.0, "budget_usd": 1.0},
            ])
            self.saves = 0

        def save(self):
            self.saves += 1

    proj = Proj()
    events: list[str] = []
    sleeps: list[float] = []
    ended = watch_rentals(proj, interval=5.0, provider=Prov(), sleep=sleeps.append, on_event=events.append, max_cycles=3)
    assert ended == ["over"] and ended_ids == ["over"]
    assert proj.state.rentals[0]["state"] == "terminated"
    assert sleeps == []  # nothing running after the first cycle, so no wait
    assert any("no running rentals left" in e for e in events)


def test_watch_rentals_keeps_waiting_while_under_budget():
    class Prov:
        def terminate_id(self, instance_id):
            raise AssertionError("should not terminate an under-budget rental")

    class Proj:
        def __init__(self):
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "ok", "state": "running", "started_at": 9_999_999_999.0, "hourly_cost": 1.0, "budget_usd": 100.0},
            ])
            self.saves = 0

        def save(self):
            self.saves += 1

    sleeps: list[float] = []
    ended = watch_rentals(Proj(), interval=7.0, provider=Prov(), sleep=sleeps.append, max_cycles=2)
    assert ended == [] and sleeps == [7.0]

# -- the budget cap must work with a protocol-conformant provider ---------------

def test_enforce_rental_budget_works_with_a_protocol_provider():
    """`RentalProvider` declares `terminate(instance)`, not `terminate_id`.

    Calling the RunPod-specific method meant a provider that followed the
    protocol raised AttributeError, the exception was swallowed, and an
    over-budget pod kept billing.
    """
    from brewery_ai.remote.rental import enforce_rental_budget

    ended: list[str] = []

    class ProtocolProvider:
        name = "fake"

        def terminate(self, instance):
            ended.append(instance.instance_id)

    class Proj:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "pod-1", "provider": "fake", "state": "running", "started_at": 100.0,
                 "hourly_cost": 1.0, "budget_usd": 1.0, "host": "1.2.3.4", "user": "root", "port": 22},
            ])

        def save(self):
            self.saves += 1

    proj = Proj()
    assert enforce_rental_budget(proj, provider=ProtocolProvider(), now=10_000.0) == ["pod-1"]
    assert ended == ["pod-1"], "the protocol method must be the one that is called"
    assert proj.state.rentals[0]["state"] == "terminated"
    assert proj.state.rentals[0]["stop_reason"] == "budget"


def test_enforce_rental_budget_still_supports_an_id_only_provider():
    """An older provider that only offers `terminate_id` must keep working."""
    from brewery_ai.remote.rental import enforce_rental_budget

    ended: list[str] = []

    class IdOnlyProvider:
        def terminate_id(self, instance_id):
            ended.append(instance_id)

    class Proj:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "pod-2", "state": "running", "started_at": 100.0, "hourly_cost": 1.0, "budget_usd": 1.0},
            ])

        def save(self):
            self.saves += 1

    assert enforce_rental_budget(Proj(), provider=IdOnlyProvider(), now=10_000.0) == ["pod-2"]
    assert ended == ["pod-2"]


def test_a_failed_teardown_is_recorded_on_the_rental():
    """The breach must be visible on the record, not only in a log line."""
    from brewery_ai.remote.rental import enforce_rental_budget

    class BadProv:
        def terminate(self, instance):
            raise RuntimeError("api down")

    class Proj:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "p1", "state": "running", "started_at": 100.0, "hourly_cost": 1.0, "budget_usd": 1.0},
            ])

        def save(self):
            self.saves += 1

    proj = Proj()
    msgs: list[str] = []
    assert enforce_rental_budget(proj, provider=BadProv(), now=10_000.0, on_event=msgs.append) == []
    rec = proj.state.rentals[0]
    assert rec["state"] == "running"  # still running: the next call retries
    assert "terminating it failed" in rec.get("budget_error", "")
    assert any("terminating it failed" in m for m in msgs)


def test_the_status_path_tells_the_user_about_a_rental_breach(tmp_path):
    """`brewery status` swallowed the breach: the pod kept billing in silence."""
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.project import Project

    project = Project.create(tmp_path / "p", "rental-status")
    project.state.rentals = [
        {"instance_id": "p1", "provider": "fake", "state": "running", "started_at": 100.0,
         "hourly_cost": 1.0, "budget_usd": 0.5, "host": "1.2.3.4", "user": "root", "port": 22},
    ]
    project.save()

    jm = JobManager(project)

    class BadProvider:
        def terminate(self, instance):
            raise RuntimeError("api down")

    import brewery_ai.remote.rental as rental_mod

    original = rental_mod._provider_for
    rental_mod._provider_for = lambda record: BadProvider()
    try:
        warnings = jm.rental_warnings()  # the check runs here
    finally:
        rental_mod._provider_for = original

    assert warnings, "the breach must be visible to the user"
    assert "budget" in warnings[0].lower(), f"the user must be told: {warnings[0]!r}"
    assert "budget" in project.state.rentals[0]["budget_error"].lower()


def test_a_missing_provider_key_is_reported_as_an_unenforceable_cap(monkeypatch):
    """Without credentials the cap cannot be enforced - the breach must say so."""
    from brewery_ai.remote.rental import enforce_rental_budget

    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)

    class Proj:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "pod-3", "provider": "runpod", "state": "running", "started_at": 100.0,
                 "hourly_cost": 1.0, "budget_usd": 1.0},
            ])

        def save(self):
            self.saves += 1

    proj = Proj()
    msgs: list[str] = []
    assert enforce_rental_budget(proj, now=10_000.0, on_event=msgs.append) == []
    assert msgs, "the user must hear about a rental that keeps billing"
    assert "RUNPOD_API_KEY" in msgs[0], msgs[0]
    assert proj.state.rentals[0]["state"] == "running"


def test_an_unknown_provider_is_not_terminated_by_the_runpod_provider(monkeypatch):
    """A record naming another provider must not be torn down by RunPod."""
    from brewery_ai.remote.rental import enforce_rental_budget

    monkeypatch.setenv("RUNPOD_API_KEY", "dummy-key-for-this-test")

    class Proj:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[
                {"instance_id": "pod-4", "provider": "vast", "state": "running", "started_at": 100.0,
                 "hourly_cost": 1.0, "budget_usd": 1.0},
            ])

        def save(self):
            self.saves += 1

    msgs: list[str] = []
    assert enforce_rental_budget(Proj(), now=10_000.0, on_event=msgs.append) == []
    assert any("vast" in m for m in msgs), msgs


def test_a_rental_target_survives_a_dict_round_trip():
    """`RentalTarget.to_dict()` writes kind "rental", but the reader only knew "ssh".

    A restored rental fell back to a LocalTarget, so a resumed job would train on
    this computer instead of the rented pod - and the budget cap with it.
    """
    from brewery_ai.remote.target import target_from_dict

    prov = FakeProvider()
    t = RentalTarget(_instance(), prov, budget_usd=10.0, ssh=FakeSSH())
    data = t.to_dict()
    assert data["kind"] == "rental"

    restored = target_from_dict(data)
    assert isinstance(restored, RentalTarget)
    assert restored.instance.instance_id == "i-123"
    assert restored.budget_usd == 10.0
    assert restored.label == t.label


def test_an_unknown_target_kind_is_not_silently_treated_as_local():
    """Falling back to a LocalTarget would run a remote job on the wrong machine."""
    from brewery_ai.remote.target import target_from_dict

    with pytest.raises(ValueError):
        target_from_dict({"kind": "quantum", "host": "1.2.3.4"})


def test_a_rental_with_an_unknown_provider_stays_remote():
    """It must not become a local target; the failure belongs at teardown."""
    from brewery_ai.remote.target import target_from_dict

    restored = target_from_dict({"kind": "rental", "host": "1.2.3.4", "provider": "nosuchprovider",
                                  "instance_id": "i-9", "budget_usd": 5.0})
    assert isinstance(restored, RentalTarget)
    assert restored.instance.instance_id == "i-9"
    with pytest.raises(ValueError):
        restored.teardown()


# -- the metered target is what a job actually runs against ----------------------

def test_the_job_manager_runs_against_the_metered_rental(tmp_path):
    """A rented pod must be reached through the capped target, not a plain SSH box."""
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.project import Project

    project = Project.create(tmp_path / "p", "rental-target")
    project.state.compute.kind = "ssh"
    project.state.compute.ssh = {"host": "1.2.3.4", "user": "root", "port": 22, "key": "/k"}
    project.state.compute.provider = "runpod"
    project.state.rentals = [
        {"instance_id": "pod-1", "provider": "runpod", "state": "running", "host": "1.2.3.4", "port": 22,
         "user": "root", "key": "/k", "hourly_cost": 1.0, "budget_usd": 2.0, "started_at": 1000.0},
    ]
    project.save()

    target = JobManager(project).target()
    assert isinstance(target, RentalTarget), "the job must run through the metered target"
    assert target.budget_usd == 2.0
    assert target.instance.instance_id == "pod-1"


def test_a_plain_ssh_server_is_not_wrapped_in_a_rental(tmp_path):
    """An SSH server the user connected to is not a rental and has no cap."""
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.project import Project

    project = Project.create(tmp_path / "p", "ssh-only")
    project.state.compute.kind = "ssh"
    project.state.compute.ssh = {"host": "1.2.3.4", "user": "root", "port": 22, "key": "/k"}
    project.state.rentals = []
    project.save()

    target = JobManager(project).target()
    assert not isinstance(target, RentalTarget)
    assert target.label == "root@1.2.3.4:22"


def test_a_terminated_rental_is_not_wrapped(tmp_path):
    """Once the pod is torn down there is nothing left to meter."""
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.project import Project

    project = Project.create(tmp_path / "p", "rented-dead")
    project.state.compute.kind = "ssh"
    project.state.compute.ssh = {"host": "1.2.3.4", "user": "root", "port": 22, "key": "/k"}
    project.state.rentals = [
        {"instance_id": "pod-1", "provider": "runpod", "state": "terminated", "host": "1.2.3.4", "port": 22,
         "user": "root", "key": "/k", "hourly_cost": 1.0, "budget_usd": 2.0, "started_at": 1000.0},
    ]
    project.save()

    assert not isinstance(JobManager(project).target(), RentalTarget)


def test_the_metered_target_refuses_to_spend_past_the_cap(tmp_path):
    """The in-process guard has to be reachable, not dead code."""
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.project import Project

    project = Project.create(tmp_path / "p", "capped")
    project.state.compute.kind = "ssh"
    project.state.compute.ssh = {"host": "1.2.3.4", "user": "root", "port": 22, "key": "/k"}
    project.state.rentals = [
        {"instance_id": "pod-1", "provider": "runpod", "state": "running", "host": "1.2.3.4", "port": 22,
         "user": "root", "key": "/k", "hourly_cost": 1.0, "budget_usd": 1.0, "started_at": time.time() - 7200},
    ]
    project.save()

    target = JobManager(project).target()

    class Provider:
        def __init__(self):
            self.terminated = []

        def terminate(self, instance):
            self.terminated.append(instance.instance_id)

    target.provider = Provider()
    with pytest.raises(RentalBudgetExceeded):
        target.run("echo hi")
    assert target.provider.terminated == ["pod-1"]


def test_a_deadline_bounded_ssh_result_terminates_the_rental():
    class DeadlineSSH:
        def run(self, cmd, *, timeout=600, input=None):
            return RunResult(124, "", "deadline")

    provider = FakeProvider()
    target = RentalTarget(_instance(), provider, budget_usd=1.0, ssh=DeadlineSSH(), started_at=time.time())
    target.instance.hourly_cost = 3600.0
    target.spent_usd = 0.9
    target._billed_until = time.time()
    with pytest.raises(RentalBudgetExceeded):
        target.run("sleep 100", timeout=None)
    assert provider.terminated == ["i-123"]


def test_a_legacy_delegate_cannot_outlive_the_deadline():
    class SlowSSH:
        def stream(self, cmd, on_line, *, input=None):
            time.sleep(0.2)
            return 0

    provider = FakeProvider()
    target = RentalTarget(_instance(), provider, budget_usd=1.0, ssh=SlowSSH(), started_at=time.time())
    target.instance.hourly_cost = 3600.0
    target.spent_usd = 0.9
    target._billed_until = time.time()
    with pytest.raises(RentalBudgetExceeded):
        target.stream("sleep 100", lambda line: None)
    assert provider.terminated == ["i-123"]


def test_a_caller_timeout_is_not_a_budget_breach():
    class SlowSSH:
        def stream(self, cmd, on_line, *, input=None):
            time.sleep(0.05)
            return 0

    provider = FakeProvider()
    target = RentalTarget(_instance(), provider, budget_usd=10.0, ssh=SlowSSH())
    with pytest.raises(TimeoutError):
        target.stream("sleep", lambda line: None, timeout=0.001)
    assert provider.terminated == []


def test_malformed_metered_records_fail_closed_but_unmetered_records_do_not():
    from brewery_ai.remote.rental import budget_reached, elapsed_hours, spent_usd

    malformed = {"state": "running", "started_at": None, "hourly_cost": 1.0, "budget_usd": 1.0}
    assert budget_reached(malformed, now=10_000.0) is True
    with pytest.raises(ValueError):
        elapsed_hours(malformed, now=10_000.0)
    with pytest.raises(ValueError):
        spent_usd(malformed, now=10_000.0)
    assert budget_reached({**malformed, "budget_usd": None}, now=10_000.0) is False


def test_restoring_a_missing_start_does_not_reset_the_meter():
    from brewery_ai.remote.rental import rental_from_dict, rental_target_from_record

    record = {"provider": "fake", "instance_id": "i-123", "state": "running", "hourly_cost": 1.0,
              "budget_usd": 2.0, "spent_usd": 0.25, "host": "1.2.3.4"}
    target = rental_target_from_record(record, ssh=FakeSSH())
    assert target.started_at is None and target.spent_usd == 0.25
    with pytest.raises(RentalBudgetExceeded):
        target.run("echo hi")
    restored = rental_from_dict(target.to_dict())
    assert restored.started_at is None and restored.spent_usd == 0.25


def test_malformed_record_teardown_is_persisted(tmp_path):
    from brewery_ai.remote.rental import enforce_rental_budget

    class Provider:
        def terminate_id(self, instance_id):
            pass

    class Project:
        def __init__(self):
            self.saves = 0
            self.state = SimpleNamespace(rentals=[{"instance_id": "bad", "state": "running", "started_at": None,
                                                   "hourly_cost": 1.0, "budget_usd": 1.0}])

        def save(self):
            self.saves += 1

    project = Project()
    assert enforce_rental_budget(project, provider=Provider(), now=10_000.0) == ["bad"]
    assert project.saves == 1
    assert project.state.rentals[0]["state"] == "terminated"
    assert "malformed" in project.state.rentals[0]["budget_error"]
