"""Automatic GPU rental (roadmap P5.3).

Provision a cloud GPU instance through a provider, drive it as a Brewery SSH target, and tear
it down - under a hard spending cap. Opt-in and confirm-gated: the agent tool wraps this and
asks before any spend. Providers are pluggable; a RunPod/Vast-style API fills in
``provision``/``terminate`` (verified against a real account), while the budget guard, target
delegation and teardown are unit-tested here with a fake provider + fake SSH target.

The cap is wall-clock: a rental record stores ``started_at`` and ``budget_usd``, and
:func:`enforce_rental_budget` terminates the instance through the provider as soon as
elapsed hours x hourly cost reaches the cap (called on job status, ``brewery rent
--list`` and before renting again). There is no background daemon; ``brewery rent
--watch`` runs the same check in a foreground loop until no running rental remains.

Spot instances pair with :meth:`brewery_ai.jobs.manager.JobManager.resume_preempted` (P5.4):
when a spot box is reclaimed the job relaunches from its latest checkpoint.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from brewery_ai.remote.sshutil import SSHSpec
from brewery_ai.remote.target import RunResult, SSHTarget

log = logging.getLogger("brewery.rental")


@dataclass
class RentalInstance:
    provider: str
    instance_id: str
    spec: SSHSpec
    hourly_cost: float
    spot: bool = False


class RentalBudgetExceeded(RuntimeError):
    """Raised when a RentalTarget's spend would exceed its cap - the instance should be torn down."""


def _finite_number(value: Any, label: str) -> float:
    """Parse a finite, non-negative meter value instead of silently treating it as zero."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return number


class RentalProvider(Protocol):
    """A cloud GPU rental API. ``provision`` returns a ready-to-SSH instance."""

    name: str

    def provision(self, *, gpu: str, spot: bool, max_hourly: float) -> RentalInstance: ...

    def terminate(self, instance: RentalInstance) -> None: ...


class RentalTarget(SSHTarget):
    """An SSH target with a wall-clock spending ceiling and deadline-bounded calls.

    ``budget_usd=None`` is the explicit legacy unmetered case. Built-in SSH targets
    receive the remaining budget as their timeout; legacy delegates get a watchdog.
    """

    kind = "rental"

    def __init__(self, instance: RentalInstance, provider: RentalProvider, budget_usd: float | None, *,
                 ssh: Any | None = None, started_at: float | None = None,
                 preserve_missing_start: bool = False):
        SSHTarget.__init__(self, instance.spec)
        self.instance = instance
        self.provider = provider
        self.metered = budget_usd is not None
        self.budget_usd = math.inf if budget_usd is None else _finite_number(budget_usd, "budget_usd")
        self.spent_usd = 0.0
        self._ssh = ssh if ssh is not None else SSHTarget(instance.spec)
        self.label = f"rental:{instance.provider}:{instance.instance_id}"
        if started_at is None:
            self.started_at = None if preserve_missing_start else time.time()
        else:
            self.started_at = _finite_number(started_at, "started_at")
        self._billed_until = self.started_at
        self.budget_error: str | None = None

    def elapsed_hours(self, now: float | None = None) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, (time.time() if now is None else float(now)) - self.started_at) / 3600.0

    def _raise_budget(self, message: str, *, terminate: bool) -> None:
        if terminate:
            try:
                self.teardown()
            except Exception as exc:  # noqa: BLE001 - retain both errors
                message = f"{message}; terminating it failed: {exc}"
                self.budget_error = message
        raise RentalBudgetExceeded(message)

    def _check_budget(self, *, terminate: bool = True) -> None:
        """Accrue and fail closed; a breach terminates the instance before raising."""
        try:
            self.accrue_elapsed()
            if not self.metered:
                return
            if self.started_at is None or self._billed_until is None:
                raise ValueError("metered rental has no valid started_at baseline")
            hourly = _finite_number(self.instance.hourly_cost, "hourly_cost")
            if hourly <= 0:
                raise ValueError("metered rental has no positive hourly_cost")
            if self.spent_usd >= self.budget_usd:
                self._raise_budget(
                    f"rental budget ${self.budget_usd:.2f} reached (${self.spent_usd:.2f} spent); tear the instance down or raise the cap",
                    terminate=terminate,
                )
        except RentalBudgetExceeded:
            raise
        except Exception as exc:
            self._raise_budget(f"malformed metered rental: {exc}", terminate=terminate)

    def accrue(self, hours: float) -> float:
        self.spent_usd += max(0.0, hours) * self.instance.hourly_cost
        return self.spent_usd

    def accrue_elapsed(self, now: float | None = None) -> float:
        if self.started_at is None or self._billed_until is None:
            return self.spent_usd
        ts = time.time() if now is None else float(now)
        if ts > self._billed_until:
            self.accrue((ts - self._billed_until) / 3600.0)
            self._billed_until = ts
        return self.spent_usd

    def resume_spend(self, spent_usd: float, *, now: float | None = None) -> None:
        recorded = _finite_number(spent_usd or 0.0, "spent_usd")
        if self.started_at is None:
            self.spent_usd = recorded
            self._billed_until = None
            return
        ts = time.time() if now is None else float(now)
        elapsed = max(0.0, (ts - self.started_at) / 3600.0)
        self.spent_usd = max(recorded, elapsed * self.instance.hourly_cost)
        self._billed_until = ts

    def _remaining_seconds(self) -> float | None:
        if not self.metered:
            return None
        self.accrue_elapsed()
        if self.started_at is None or self._billed_until is None:
            raise ValueError("metered rental has no valid started_at baseline")
        hourly = _finite_number(self.instance.hourly_cost, "hourly_cost")
        if hourly <= 0:
            raise ValueError("metered rental has no positive hourly_cost")
        return max(0.0, self.budget_usd - self.spent_usd) / hourly * 3600.0

    @staticmethod
    def _accepts_timeout(method: Any) -> bool:
        import inspect
        try:
            parameters = inspect.signature(method).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(p.name == "timeout" or p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters)

    def _invoke(self, name: str, *args: Any, timeout: float | None, kwargs: dict[str, Any]) -> Any:
        import queue
        import subprocess
        import threading

        self._check_budget(terminate=True)
        try:
            remaining = self._remaining_seconds()
        except Exception as exc:
            self._raise_budget(f"malformed metered rental: {exc}", terminate=True)
        budget_bounded = remaining is not None and (timeout is None or timeout >= remaining)
        effective = remaining if budget_bounded else timeout
        method = getattr(self._ssh, name)

        def finish(result: Any = None, error: BaseException | None = None) -> Any:
            if error is not None and budget_bounded and isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
                self._raise_budget(f"rental call exceeded the remaining budget for {name}", terminate=True)
            if isinstance(result, RunResult) and result.code == 124 and budget_bounded:
                self._raise_budget(f"rental call exceeded the remaining budget for {name}", terminate=True)
            self._check_budget(terminate=True)
            if error is not None:
                raise error
            return result

        if effective is None or self._accepts_timeout(method):
            try:
                result = method(*args, **kwargs) if effective is None else method(*args, timeout=effective, **kwargs)
            except BaseException as exc:
                return finish(error=exc)
            return finish(result=result)

        # Legacy delegates without timeout support still cannot outlive the deadline.
        result_queue: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                result_queue.put((True, method(*args, **kwargs)))
            except BaseException as exc:  # noqa: BLE001 - transfer to caller
                result_queue.put((False, exc))

        threading.Thread(target=worker, daemon=True, name=f"rental-{name}-deadline").start()
        try:
            ok, value = result_queue.get(timeout=max(0.0, effective))
        except queue.Empty:
            if budget_bounded:
                self._raise_budget(f"rental call exceeded the remaining budget for {name}", terminate=True)
            if name == "run":
                result = RunResult(124, "", f"{name} timed out after {effective}s")
                self._check_budget(terminate=True)
                return result
            self._check_budget(terminate=True)
            raise TimeoutError(f"{name} timed out after {effective}s") from None
        return finish(result=value if ok else None, error=None if ok else value)

    def run(self, cmd: str, *, timeout: float | None = 600, input: str | None = None) -> RunResult:
        return self._invoke("run", cmd, timeout=timeout, kwargs={"input": input})

    def stream(self, cmd: str, on_line, *, input: str | None = None, timeout: float | None = None) -> int:
        return self._invoke("stream", cmd, on_line, timeout=timeout, kwargs={"input": input})

    def put(self, local, remote, *, timeout: float | None = None) -> None:
        self._invoke("put", local, remote, timeout=timeout, kwargs={})

    def get(self, remote, local, *, timeout: float | None = None) -> None:
        self._invoke("get", remote, local, timeout=timeout, kwargs={})

    def test(self, *, timeout: float | None = None) -> RunResult:
        return self._invoke("test", timeout=timeout, kwargs={})

    def teardown(self) -> None:
        terminate = getattr(self.provider, "terminate", None)
        if callable(terminate):
            terminate(self.instance)
        else:
            terminate_id = getattr(self.provider, "terminate_id", None)
            if not callable(terminate_id):
                raise AttributeError("rental provider supports neither terminate nor terminate_id")
            terminate_id(self.instance.instance_id)

    def to_dict(self) -> dict:
        return {**self.instance.spec.to_dict(), "kind": "rental", "label": self.label,
                "provider": self.instance.provider, "instance_id": self.instance.instance_id,
                "spot": self.instance.spot, "budget_usd": self.budget_usd if self.metered else None,
                "started_at": self.started_at, "spent_usd": self.spent_usd,
                "hourly_cost": self.instance.hourly_cost}


class _LazyProvider:
    """A rental provider that resolves the real one only when it is used.

    Restoring a rental target must not need the provider's credentials: the pod is
    reached over SSH, and only tearing it down needs the API key. A missing key then
    fails at teardown, where it belongs, instead of at load time.
    """

    def __init__(self, name: str):
        self.name = name
        self._inner: Any | None = None

    def _resolve(self) -> Any:
        if self._inner is None:
            self._inner = provider_for_name(self.name)
        return self._inner

    def terminate(self, instance: RentalInstance) -> None:
        self._resolve().terminate(instance)

    def terminate_id(self, instance_id: str) -> None:
        self._resolve().terminate_id(instance_id)

    def provision(self, *, gpu: str, spot: bool = False, max_hourly: float = 1.0, name: str | None = None) -> RentalInstance:
        return self._resolve().provision(gpu=gpu, spot=spot, max_hourly=max_hourly, name=name)


def provider_for_name(name: str) -> Any:
    """The rental provider called ``name`` (RunPod is the only one so far)."""
    key = str(name or "runpod").strip().lower()
    if key in ("runpod", ""):
        from brewery_ai.remote.runpod import RunPodProvider

        return RunPodProvider()
    raise ValueError(f"unknown rental provider {name!r}")


def rental_target_from_record(record: dict[str, Any], *, ssh: Any | None = None, spec: dict[str, Any] | None = None) -> RentalTarget:
    """The live target for a recorded rental, with its spending cap attached.

    This is what a job runs against: the pod is an ordinary SSH box, but every call
    through it is metered, so a job cannot keep spending past the cap it was given.
    ``spec`` overrides where to connect (a restarted pod comes back with a new IP).
    """
    instance = _instance_from_record(record, spec=spec)
    started = record.get("started_at")
    budget = record.get("budget_usd")
    target = RentalTarget(
        instance,
        _LazyProvider(instance.provider),
        budget_usd=None if budget is None else _finite_number(budget, "budget_usd"),
        ssh=ssh,
        started_at=None if started is None else _finite_number(started, "started_at"),
        preserve_missing_start=True,
    )
    target.resume_spend(record.get("spent_usd") or 0.0)
    return target


def find_rental_record(compute_ssh: dict[str, Any] | None, rentals: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The running rental that ``compute_ssh`` points at, if there is one.

    An exact host+port match is the sure answer. Failing that, a single running rental
    from the same provider is taken as the match: a pod that restarted comes back with
    a new IP and port, and an unmetered pod is exactly what the cap exists to prevent.
    """
    if not compute_ssh:
        return None
    running = [r for r in rentals or [] if r.get("state") == "running"]
    if not running:
        return None
    host = str(compute_ssh.get("host") or "")
    port = compute_ssh.get("port")
    for record in running:
        if str(record.get("host") or "") != host:
            continue
        if port is not None and int(record.get("port") or 22) != int(port):
            continue
        return record
    provider = str(compute_ssh.get("provider") or "").strip().lower()
    same_provider = [r for r in running if str(r.get("provider") or "").strip().lower() == provider]
    if len(same_provider) == 1:
        return same_provider[0]
    return None


def rental_from_dict(data: dict[str, Any]) -> RentalTarget:
    """Rebuild a :class:`RentalTarget` from its persisted form.

    The provider is resolved lazily, so restoring a target does not need the
    provider's API key: the pod is reached over SSH, and only tearing it down needs
    the key. A provider Brewery does not know is therefore still a remote target - the
    error surfaces at teardown, where the money is, not here.
    """
    name = str(data.get("provider") or "runpod")
    spec = SSHSpec(
        host=str(data.get("host") or ""),
        user=str(data.get("user") or "root"),
        port=int(data.get("port") or 22),
        key=data.get("key"),
        options=list(data.get("options") or []),
        provider=name,
    )
    instance = RentalInstance(
        provider=name,
        instance_id=str(data.get("instance_id") or ""),
        spec=spec,
        hourly_cost=float(data.get("hourly_cost") or 0.0),
        spot=bool(data.get("spot")),
    )
    target = RentalTarget(
        instance,
        _LazyProvider(name),
        budget_usd=None if data.get("budget_usd") is None else _finite_number(data.get("budget_usd"), "budget_usd"),
        started_at=None if data.get("started_at") is None else _finite_number(data.get("started_at"), "started_at"),
        preserve_missing_start=True,
    )
    # Keep the meter where it was: a restored target must not start the cap over.
    target.resume_spend(data.get("spent_usd") or 0.0)
    return target



# -- persisted rental records: wall-clock budget enforcement ----------------------

def elapsed_hours(record: dict[str, Any], *, now: float | None = None) -> float:
    """Billed hours for a running record, failing closed for a broken metered record."""
    if record.get("state") != "running":
        return 0.0
    metered = record.get("budget_usd") is not None
    try:
        raw_started = record.get("started_at")
        if raw_started is None:
            raise ValueError("started_at is missing")
        started = _finite_number(raw_started, "started_at")
        if started <= 0:
            raise ValueError("started_at must be positive")
        current = float(time.time() if now is None else now)
        if not math.isfinite(current):
            raise ValueError("now must be finite")
    except (TypeError, ValueError) as exc:
        if metered:
            raise ValueError(f"cannot bill malformed metered rental: {exc}") from exc
        return 0.0
    return max(0.0, current - started) / 3600.0


def spent_usd(record: dict[str, Any], *, now: float | None = None) -> float:
    """Return recorded/elapsed spend, or reject malformed running metered data."""
    running = record.get("state") == "running"
    metered = running and record.get("budget_usd") is not None
    try:
        recorded = _finite_number(record.get("spent_usd") or 0.0, "spent_usd")
        hourly = _finite_number(record.get("hourly_cost") or 0.0, "hourly_cost")
        if metered and hourly <= 0:
            raise ValueError("hourly_cost must be positive for a metered rental")
        elapsed = elapsed_hours(record, now=now) if running else 0.0
    except (TypeError, ValueError) as exc:
        if metered:
            raise ValueError(f"cannot bill malformed metered rental: {exc}") from exc
        return 0.0
    return max(recorded, elapsed * hourly)


def budget_reached(record: dict[str, Any], *, now: float | None = None) -> bool:
    """True at the cap; malformed running metered records fail closed as reached."""
    if record.get("state") != "running" or record.get("budget_usd") is None:
        return False
    try:
        cap = _finite_number(record.get("budget_usd"), "budget_usd")
        return cap <= 0.0 or spent_usd(record, now=now) >= cap
    except (TypeError, ValueError):
        return True


def _instance_from_record(record: dict[str, Any], *, spec: dict[str, Any] | None = None) -> RentalInstance:
    """Rebuild the :class:`RentalInstance` a rental record describes.

    The provider protocol terminates an *instance*, not a bare id, so the record
    has to be turned back into one. Fields a legacy record may not carry fall back
    to harmless defaults - the teardown only needs the instance id. ``spec`` overrides
    where to connect (a restarted pod comes back with a new IP or port).
    """
    src = spec if spec is not None else record
    ssh_spec = SSHSpec(
        host=str(src.get("host") or ""),
        user=str(src.get("user") or "root"),
        port=int(src.get("port") or 22),
        key=src.get("key"),
        provider=record.get("provider"),
    )
    return RentalInstance(
        provider=str(record.get("provider") or "unknown"),
        instance_id=str(record.get("instance_id") or ""),
        spec=ssh_spec,
        hourly_cost=float(record.get("hourly_cost") or 0.0),
        spot=bool(record.get("spot")),
    )


def _terminate_rental(provider: Any, record: dict[str, Any], instance_id: str) -> None:
    """Tear a rental down through the provider protocol.

    :class:`RentalProvider` declares ``terminate(instance)``. Calling the RunPod-specific
    ``terminate_id`` instead meant that a provider following the protocol raised
    ``AttributeError``, the exception was swallowed, and an over-budget pod kept
    billing. The id-based form is still used when a provider offers nothing else.
    """
    terminate = getattr(provider, "terminate", None)
    if callable(terminate):
        terminate(_instance_from_record(record))
        return
    provider.terminate_id(instance_id)


def enforce_rental_budget(project: Any, *, provider: Any | None = None, now: float | None = None, on_event: Callable[[str], None] | None = None) -> list[str]:
    """Terminate over-budget or malformed metered rentals and persist every change."""
    rentals = list(getattr(project.state, "rentals", None) or [])
    ended: list[str] = []
    changed = False
    try:
        for record in rentals:
            if not budget_reached(record, now=now):
                continue
            instance_id = str(record.get("instance_id") or "?")
            malformed: Exception | None = None
            try:
                spent = spent_usd(record, now=now)
                cap = _finite_number(record.get("budget_usd"), "budget_usd")
            except Exception as exc:  # noqa: BLE001 - a broken meter still requires teardown
                malformed = exc
                try:
                    spent = _finite_number(record.get("spent_usd") or 0.0, "spent_usd")
                except Exception:  # noqa: BLE001 - use a safe display value
                    spent = 0.0
                try:
                    cap = _finite_number(record.get("budget_usd"), "budget_usd")
                except Exception:  # noqa: BLE001 - use a safe display value
                    cap = 0.0
            try:
                prov = provider if provider is not None else _provider_for(record)
                _terminate_rental(prov, record, instance_id)
            except Exception as exc:  # noqa: BLE001 - a failed teardown is reported, never hides the breach
                detail = f"; malformed metered record: {malformed}" if malformed is not None else ""
                msg = f"rental budget reached for {instance_id} (${spent:.2f} of ${cap:.2f}){detail} but terminating it failed: {exc}"
                log.warning(msg)
                record["budget_error"] = msg
                changed = True
                if on_event is not None:
                    on_event(msg)
                continue
            record["state"] = "terminated"
            record["stop_reason"] = "budget"
            record["terminated_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)) if now is not None else time.strftime("%Y-%m-%d %H:%M:%S")
            record["spent_usd"] = round(spent, 4)
            if malformed is not None:
                record["budget_error"] = f"terminated after malformed metered record: {malformed}"
            else:
                record.pop("budget_error", None)
            ended.append(instance_id)
            changed = True
            msg = f"rental budget reached for {instance_id}: terminated it (${spent:.2f} of ${cap:.2f})"
            log.info(msg)
            if on_event is not None:
                on_event(msg)
    finally:
        # A lone teardown error is still a state change and must survive a restart.
        if changed:
            project.state.rentals = rentals
            project.save()
    return ended

def watch_rentals(
    project: Any,
    *,
    interval: float = 30.0,
    provider: Any | None = None,
    sleep: Callable[[float], None] | None = None,
    on_event: Callable[[str], None] | None = None,
    max_cycles: int | None = None,
) -> list[str]:
    """Foreground supervisor: enforce the cap until no running rental remains.

    Each cycle calls :func:`enforce_rental_budget` and then checks whether any rental is still
    ``running``. Returns the instance ids terminated by this call. ``max_cycles`` bounds the
    loop for tests (``None`` means run until the last rental stops).
    """
    sleep = time.sleep if sleep is None else sleep
    ended: list[str] = []
    cycles = 0
    while True:
        ended += enforce_rental_budget(project, provider=provider, on_event=on_event)
        running = [r for r in (getattr(project.state, "rentals", None) or []) if r.get("state") == "running"]
        if not running:
            if on_event is not None:
                on_event("no running rentals left")
            return ended
        cycles += 1
        if max_cycles is not None and cycles >= max_cycles:
            return ended
        sleep(interval)


def _provider_for(record: dict[str, Any]) -> Any:
    """The provider that can terminate ``record``.

    RunPod is the only rental provider so far, but the record names the provider that
    created the instance, so the lookup follows it. A record without a usable provider
    (or without the API key it needs) raises - the caller reports the breach instead of
    letting the pod bill past its cap in silence.
    """
    name = str(record.get("provider") or "runpod").strip().lower()
    if name not in ("runpod", ""):
        raise RuntimeError(f"no provider named {name!r} can terminate this rental")

    from brewery_ai.remote.runpod import RunPodProvider

    try:
        return RunPodProvider()
    except Exception as exc:  # noqa: BLE001 - a missing key means the cap cannot be enforced
        raise RuntimeError(f"cannot reach RunPod to stop the rental: {exc}") from exc
