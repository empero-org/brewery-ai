"""RunPod rental provider and entry points: fake HTTP transport, no account needed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from brewery_ai.remote import runpod
from brewery_ai.remote.rental import RentalInstance
from brewery_ai.remote.runpod import RunPodError, RunPodProvider, gpu_type_id
from brewery_ai.remote.sshutil import SSHSpec


class FakeRunPod:
    """Minimal stand-in for the RunPod REST API."""

    def __init__(self, *, cost=0.44, ready_after=1, status="RUNNING", ip="1.2.3.4", port=2222):
        self.cost = cost
        self.ready_after = ready_after
        self.status = status
        self.ip = ip
        self.port = port
        self.calls = []
        self.polls = 0

    def __call__(self, method, path, body=None):
        self.calls.append((method, path, body))
        if method == "POST" and path == "/pods":
            return {"id": "pod-1", "costPerHr": self.cost, "desiredStatus": "RUNNING"}
        if method == "GET" and path == "/pods/pod-1":
            self.polls += 1
            pod = {"id": "pod-1", "desiredStatus": self.status, "costPerHr": self.cost}
            if self.polls >= self.ready_after:
                pod.update(publicIp=self.ip, portMappings={"22": self.port})
            return pod
        if method == "DELETE" and path == "/pods/pod-1":
            return {}
        raise AssertionError(f"unexpected RunPod call {method} {path}")


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _provider(http, clock=None, **kw):
    clock = clock or FakeClock()
    return RunPodProvider(http=http, public_key="ssh-ed25519 AAAA test", ssh_key="/tmp/brewery_key", sleep=clock.sleep, clock=clock, poll_interval=5.0, wait_timeout=60.0, **kw)


def test_gpu_type_id_maps_catalog_keys_names_and_raw_ids():
    assert gpu_type_id("rtx4090") == "NVIDIA GeForce RTX 4090"

    assert gpu_type_id("NVIDIA GeForce RTX 4090") == "NVIDIA GeForce RTX 4090"
    assert gpu_type_id("a100_80") == "NVIDIA A100 80GB PCIe"
    assert gpu_type_id("NVIDIA H100 80GB HBM3") == "NVIDIA H100 80GB HBM3"
    with pytest.raises(RunPodError):
        gpu_type_id("nonsense")


def test_provision_creates_polls_and_returns_an_instance():
    api = FakeRunPod(ready_after=2)
    clock = FakeClock()
    instance = _provider(api, clock).provision(gpu="rtx4090", spot=True, max_hourly=1.0)
    assert isinstance(instance, RentalInstance)
    assert instance.provider == "runpod" and instance.instance_id == "pod-1"
    assert instance.hourly_cost == 0.44 and instance.spot is True
    assert instance.spec.host == "1.2.3.4" and instance.spec.port == 2222 and instance.spec.user == "root"
    assert instance.spec.key.endswith("brewery_key")
    post = api.calls[0]
    assert post[0] == "POST" and post[1] == "/pods"
    body = post[2]
    assert body["gpuTypeIds"] == ["NVIDIA GeForce RTX 4090"]
    assert body["interruptible"] is True and body["ports"] == ["22/tcp"]
    assert body["env"] == {"PUBLIC_KEY": "ssh-ed25519 AAAA test"}
    assert api.polls == 2 and clock.now == 1005.0


def test_provision_refuses_a_pod_above_max_hourly_and_terminates_it():
    api = FakeRunPod(cost=3.5)
    with pytest.raises(RunPodError, match="above the"):
        _provider(api).provision(gpu="h100", max_hourly=1.0)
    assert ("DELETE", "/pods/pod-1", None) in api.calls


def test_provision_times_out_and_terminates():
    api = FakeRunPod(ready_after=100)
    with pytest.raises(RunPodError, match="not ready"):
        _provider(api).provision(gpu="rtx4090", max_hourly=5.0)
    assert ("DELETE", "/pods/pod-1", None) in api.calls


def test_provision_stops_when_the_pod_dies():
    api = FakeRunPod(status="EXITED")
    with pytest.raises(RunPodError, match="ended while starting"):
        _provider(api).provision(gpu="rtx4090", max_hourly=5.0)
    assert ("DELETE", "/pods/pod-1", None) in api.calls


def test_terminate_deletes_the_pod():
    api = FakeRunPod()
    provider = _provider(api)
    instance = provider.provision(gpu="rtx4090", max_hourly=1.0)
    provider.terminate(instance)
    assert api.calls[-1] == ("DELETE", "/pods/pod-1", None)


def test_provider_needs_an_api_key(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(RunPodError, match="RUNPOD_API_KEY"):
        RunPodProvider()


def _rent_args(project, **kw):
    base = dict(project=str(project.root), gpu="rtx4090", hours=1.0, budget=1.0, max_hourly=None, spot=False, yes=True, list=False, terminate=None)
    base.update(kw)
    return SimpleNamespace(**base)


class FakeProvider:
    calls: list[dict] = []
    terminated: list[str] = []

    def __init__(self, *a, **k):
        pass

    def provision(self, **kw):
        FakeProvider.calls.append(kw)
        spec = SSHSpec(host="1.2.3.4", user="root", port=2222, key="/k")
        return RentalInstance(provider="runpod", instance_id="pod-1", spec=spec, hourly_cost=0.34, spot=bool(kw.get('spot')))

    def terminate_id(self, pod_id):
        FakeProvider.terminated.append(pod_id)


def _fresh_provider(monkeypatch):
    FakeProvider.calls = []
    FakeProvider.terminated = []
    monkeypatch.setattr(runpod, "RunPodProvider", FakeProvider)


def test_rent_cli_refuses_over_budget(project, monkeypatch, capsys):
    from brewery_ai import cli

    _fresh_provider(monkeypatch)
    assert cli._rent(_rent_args(project, hours=2.0, budget=0.5)) == 2
    assert "above the $0.50 budget" in capsys.readouterr().out
    assert FakeProvider.calls == []


def test_rent_cli_needs_confirmation(project, monkeypatch, capsys):
    from brewery_ai import cli

    _fresh_provider(monkeypatch)
    assert cli._rent(_rent_args(project, yes=False, budget=2.0)) == 2
    assert "pass --yes" in capsys.readouterr().out
    assert FakeProvider.calls == []


def test_rent_cli_provisions_records_and_switches_compute(project, monkeypatch, capsys):
    from brewery_ai import cli
    from brewery_ai.project import Project

    _fresh_provider(monkeypatch)
    assert cli._rent(_rent_args(project, budget=1.0)) == 0
    out = capsys.readouterr().out
    assert "rented pod-1" in out and "$0.34/h" in out
    assert FakeProvider.calls == [{"gpu": "rtx4090", "spot": False, "max_hourly": 1.0}]
    reloaded = Project.load(project.root)
    assert reloaded.state.rentals[0]["instance_id"] == "pod-1"
    assert reloaded.state.compute.kind == "ssh" and reloaded.state.compute.ssh["host"] == "1.2.3.4"


def test_rent_cli_list_and_terminate(project, monkeypatch, capsys):
    from brewery_ai import cli
    from brewery_ai.project import Project

    _fresh_provider(monkeypatch)
    project.state.rentals = [{"instance_id": "pod-1", "gpu": "rtx4090", "hourly_cost": 0.34, "state": "running", "created": "2026-12-15 10:00:00"}]
    project.save()
    assert cli._rent(_rent_args(project, gpu=None, hours=None, budget=None, list=True)) == 0
    assert "pod-1" in capsys.readouterr().out
    assert cli._rent(_rent_args(project, gpu=None, hours=None, budget=None, terminate="pod-1")) == 0
    assert FakeProvider.terminated == ["pod-1"]
    assert Project.load(project.root).state.rentals[0]["state"] == "terminated"


def test_rent_cli_is_registered():
    from brewery_ai import cli

    args = cli._parser().parse_args(["rent", "rtx4090", "--hours", "2", "--budget", "5", "--spot", "--yes"])
    assert args.cmd == "rent" and args.gpu == "rtx4090" and args.hours == 2.0 and args.budget == 5.0 and args.spot and args.yes


def _tool_ctx(project, fake_ui):
    from brewery_ai.agent.tools.base import ToolContext
    from brewery_ai.jobs.manager import JobManager
    from brewery_ai.settings import Settings

    return ToolContext(project=project, ui=fake_ui, settings=Settings(), backend=SimpleNamespace(), jobs=JobManager(project))


def test_rent_gpu_agent_tool_asks_then_rents_and_terminates(project, fake_ui, monkeypatch):
    from brewery_ai.agent.tools.base import ToolCall, run_tool

    _fresh_provider(monkeypatch)
    ctx = _tool_ctx(project, fake_ui)
    text, err = run_tool(ToolCall("t1", "rent_gpu", {"gpu": "rtx4090", "hours": 1.0, "budget_usd": 1.0, "spot": True}), ctx)
    assert not err, text
    assert "pod-1" in text and "0.34" in text
    assert FakeProvider.calls[0]["spot"] is True
    assert project.state.rentals[0]["instance_id"] == "pod-1"
    assert project.state.compute.kind == "ssh"
    text, err = run_tool(ToolCall("t2", "terminate_rental", {"instance_id": "pod-1"}), ctx)
    assert not err, text
    assert FakeProvider.terminated == ["pod-1"]
    assert project.state.rentals[0]["state"] == "terminated"


def test_rent_gpu_agent_tool_refuses_over_budget(project, fake_ui, monkeypatch):
    from brewery_ai.agent.tools.base import ToolCall, run_tool

    _fresh_provider(monkeypatch)
    ctx = _tool_ctx(project, fake_ui)
    text, err = run_tool(ToolCall("t1", "rent_gpu", {"gpu": "rtx4090", "hours": 10.0, "budget_usd": 1.0}), ctx)
    assert err and "above the" in text
    assert FakeProvider.calls == []



def test_rent_cli_list_terminates_a_rental_over_budget(project, monkeypatch, capsys):
    from brewery_ai import cli
    from brewery_ai.project import Project

    _fresh_provider(monkeypatch)
    project.state.rentals = [{"instance_id": "pod-1", "gpu": "rtx4090", "hourly_cost": 0.34, "budget_usd": 0.5, "state": "running", "created": "2026-12-15 10:00:00", "started_at": 1.0}]
    project.save()
    assert cli._rent(_rent_args(project, gpu=None, hours=None, budget=None, list=True)) == 0
    out = capsys.readouterr().out
    assert "budget reached" in out
    assert FakeProvider.terminated == ["pod-1"]
    rec = Project.load(project.root).state.rentals[0]
    assert rec["state"] == "terminated" and rec["stop_reason"] == "budget"


def test_rent_cli_records_the_start_time(project, monkeypatch, capsys):
    from brewery_ai import cli
    from brewery_ai.project import Project

    _fresh_provider(monkeypatch)
    assert cli._rent(_rent_args(project, budget=1.0)) == 0
    rec = Project.load(project.root).state.rentals[0]
    assert isinstance(rec.get("started_at"), float) and rec["budget_usd"] == 1.0
