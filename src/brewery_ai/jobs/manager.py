"""Launching and following training jobs, locally or on an SSH server.

Each job lives in ``<project>/runs/<job_id>/`` locally. For remote jobs the
same folder is mirrored to ``<remote root>/runs/<job_id>/`` and results are
fetched back on demand. Jobs survive the REPL being closed: the worker runs
detached and reports through ``status.json``.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from brewery_ai.project import Project
from brewery_ai.remote import bootstrap
from brewery_ai.remote.target import LocalTarget, SSHTarget, target_from_dict
from brewery_ai.train.config import TrainJob
from brewery_ai.train.status import STOP_FILE, TERMINAL, read_status

log = logging.getLogger("brewery.jobs")

FINISHED = ("completed", "failed", "stopped", "crashed", "cancelled")
RUNNING = ("preparing", "loading_model", "training", "saving", "stopping")


def active_job(jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The job the user most likely means: the newest running one, else the newest unfinished one, else the latest."""
    for j in reversed(jobs):
        if j.get("state") in RUNNING:
            return j
    for j in reversed(jobs):
        if j.get("state") not in FINISHED:
            return j
    return jobs[-1] if jobs else None


def _pid_alive(pid: int | None, token: str | None = None) -> bool:
    """Is ``pid`` still one of our training processes? Thin wrapper over status.pid_alive.

    When ``token`` is given (the job id the launcher puts in ``BREWERY_JOB_ID``) the process
    must carry it in its environment; without one (older records) the command line must look
    like a Brewery worker, because PIDs get reused after a restart.
    """
    if not pid:
        return False
    from brewery_ai.train.status import pid_alive

    return pid_alive(pid, token, None if token is not None else ("brewery_ai", "homebrew_ai"))



def should_retry_preempted(state: str, has_checkpoint: bool, retries: int, max_retries: int) -> bool:
    """Spot-preemption guard: retry only a job that crashed (its instance was reclaimed) or was
    stopped by the user, left a checkpoint behind, and is still under the retry cap. A clean
    completed job, a crash with no checkpoint (nothing to resume from), or an exhausted budget
    all say no.
    """
    return state in ("crashed", "stopped") and has_checkpoint and retries < max_retries


class JobManager:
    def __init__(self, project: Project):
        self.project = project

    # -- targets -------------------------------------------------------------

    def target(self, record: dict[str, Any] | None = None) -> LocalTarget | SSHTarget:
        if record and record.get("target_spec"):
            return target_from_dict(record["target_spec"])
        compute = self.project.state.compute
        if compute.kind == "ssh" and compute.ssh:
            # A rented pod is an SSH box, but it bills by the hour: run against the
            # metered target so a job cannot spend past its cap.
            from brewery_ai.remote.rental import find_rental_record, rental_target_from_record

            rental = find_rental_record(compute.ssh, getattr(self.project.state, "rentals", None))
            if rental is not None:
                return rental_target_from_record(rental, spec=compute.ssh)
            return target_from_dict({"kind": "ssh", **compute.ssh})
        return LocalTarget()

    def local_run_dir(self, job_id: str) -> Path:
        return self.project.runs_dir / job_id

    # -- staging -------------------------------------------------------------

    def stage(self, job: TrainJob, train_file: Path, eval_file: Path | None, images_dir: Path | None = None) -> Path:
        """Create ``runs/<job_id>/`` with job.yaml and a copy of the data."""
        run_dir = self.local_run_dir(job.job_id)
        (run_dir / "data").mkdir(parents=True, exist_ok=True)
        staged = job.model_copy(deep=True)

        def staged_rel(value: str, default_dir: str = "data") -> Path:
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                path = Path(default_dir) / path.name
            return path

        train_rel = staged_rel(staged.data.train)
        staged.data.train = str(train_rel)
        train_dest = run_dir / train_rel
        train_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(train_file, train_dest)
        if eval_file and staged.data.eval:
            eval_rel = staged_rel(staged.data.eval)
            staged.data.eval = str(eval_rel)
            eval_dest = run_dir / eval_rel
            eval_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(eval_file, eval_dest)
        if images_dir is not None and images_dir.is_dir():
            dest = run_dir / train_rel.parent / "images"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(images_dir, dest)
        staged.save(run_dir / "job.yaml")
        return run_dir

    # -- launching -----------------------------------------------------------

    def live_local_jobs(self) -> list[dict[str, Any]]:
        """The jobs that are still running on this machine.

        A job counts as live when its process is alive - not when its record says so:
        a hard kill leaves the record saying "training".
        """
        out: list[dict[str, Any]] = []
        for record in self.project.state.jobs:
            if (record.get("target_spec") or {}).get("kind") not in (None, "local"):
                continue  # a remote job bills a rented GPU, not this one
            if record.get("state") not in RUNNING:
                continue
            if _pid_alive(record.get("pid"), record.get("job_token")):
                out.append(record)
        return out

    def warn_if_a_job_is_running(self) -> str:
        """Say loudly when a second job would share this machine's GPU.

        The user asked for a warning rather than a refusal: on a unified-memory box
        (this GB10 has 121.6 GB of one pool) two jobs that do not fit together make the
        *kernel* kill the worker, and a host OOM takes the whole machine with it.

        Returns the warning (empty when there is nothing to warn about), so the caller
        can pass it on to whoever asked for the job.
        """
        running = self.live_local_jobs()
        if not running:
            return ""
        names = ", ".join(str(r.get("job_id")) for r in running)
        return (
            f"WARNING: {names} is still running on this machine. Starting another job here shares one "
            "GPU and one memory pool: if the two jobs do not fit together, the kernel kills the worker "
            "(a host OOM, which can take the whole machine down). Stop the running job first, or "
            "run this one on a rented GPU."
        )

    def launch(self, job: TrainJob, *, hf_token: str | None = None) -> dict[str, Any]:
        return self.launch_chain([job], hf_token=hf_token)[0]

    def launch_chain(self, jobs: list[TrainJob], *, hf_token: str | None = None, resume: bool = False) -> list[dict[str, Any]]:
        """Start one job, or several stages that run back-to-back (``brewery chain``)."""
        for job in jobs:
            if not (self.local_run_dir(job.job_id) / "job.yaml").exists():
                raise FileNotFoundError(f"job {job.job_id} is not staged")
        target = self.target()
        gpu_warning = ""
        if isinstance(target, LocalTarget):
            # Two jobs on one GPU can exceed the memory pool. On a unified-memory box
            # that is a host OOM, not a worker crash, so it is said out loud.
            gpu_warning = self.warn_if_a_job_is_running()
            if gpu_warning:
                log.warning(gpu_warning)
                print(f"! {gpu_warning}", file=sys.stderr)
        chain_id = jobs[0].job_id
        nproc = max(jobs[0].runtime.num_gpus, 1)
        job_files = [f"{j.job_id}/job.yaml" for j in jobs]
        verb = ["train", job_files[0]] if len(jobs) == 1 else ["chain", *job_files]
        if resume:
            verb = verb + ["--resume"]  # spot-resume: continue from the latest checkpoint
        log_name = f"{chain_id}/train.log" if len(jobs) == 1 else f"chain-{chain_id}.log"
        base_record = {
            "base_model": jobs[0].base_model,
            "modality": jobs[0].modality,
            "target": target.label,
            "target_spec": target.to_dict(),
            "launched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "state": "queued",
            "chain_id": chain_id if len(jobs) > 1 else None,
            "num_gpus": nproc,
            "gpu_warning": gpu_warning or None,
        }
        if isinstance(target, LocalTarget):
            runs = self.project.runs_dir
            cmd = [sys.executable, "-m", "brewery_ai", *verb]
            if nproc > 1:
                cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "-m", "brewery_ai", *verb]
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", BREWERY_JOB_ID=jobs[0].job_id)
            if hf_token:
                env["HF_TOKEN"] = hf_token
            # the child inherits its own handle: close ours right after Popen, or every launch in
            # a long-lived session leaks one (and on Windows keeps the log locked)
            with open(runs / log_name, "ab") as log_file:
                kwargs: dict[str, Any] = {"cwd": runs, "stdout": log_file, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL, "env": env}
                if sys.platform == "win32":
                    kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
                else:
                    kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **kwargs)
            extra = {"pid": proc.pid, "log": str(runs / log_name), "job_token": jobs[0].job_id}
        else:
            root = self.project.state.compute.remote_root or bootstrap.remote_root(target)
            pkg = bootstrap.sync_worker(target, root)  # the worker always matches this version of Brewery
            for job in jobs:
                target.put(self.local_run_dir(job.job_id), f"{root}/runs/{job.job_id}")
            launcher = "-m brewery_ai"
            if nproc > 1:
                launcher = f"-m torch.distributed.run --nproc_per_node={nproc} -m brewery_ai"
            prefix = bootstrap.worker_prefix(root, pkg).replace("-m brewery_ai", launcher)
            inner = prefix + " " + " ".join(shlex.quote(v) for v in verb)
            remote_cmd = (
                f"cd {shlex.quote(root + '/runs')} && IFS= read -r HF_TOKEN; export HF_TOKEN; export BREWERY_JOB_ID=" + shlex.quote(jobs[0].job_id) + "; "
                f'[ -n "$HF_TOKEN" ] || unset HF_TOKEN; '
                f"nohup setsid bash -c {shlex.quote(inner)} > {shlex.quote(log_name)} 2>&1 < /dev/null & echo $!"
            )
            res = target.run(remote_cmd, input=(hf_token or "") + "\n", timeout=300)
            res.raise_for_error("starting the training job")
            extra = {"pid": int(res.stdout.strip().splitlines()[-1]), "remote_root": root, "remote_log": f"{root}/runs/{log_name}", "job_token": jobs[0].job_id}
        records = []
        for job in jobs:
            record = {
                **base_record,
                "job_id": job.job_id,
                "objective": job.objective,
                "method": job.method,
                "stage": job.stage,
                "init_from": job.init_from.job_id if job.init_from else None,
                "run_dir": str(self.local_run_dir(job.job_id)),
                **extra,
            }
            if isinstance(target, SSHTarget):
                record["remote_run_dir"] = f"{extra['remote_root']}/runs/{job.job_id}"
            self.project.state.jobs.append(record)
            records.append(record)
        self.project.save()
        return records

    # -- status --------------------------------------------------------------

    def _remote_status(self, target: SSHTarget, record: dict[str, Any], log_lines: int) -> tuple[dict | None, bool, str]:
        rd = shlex.quote(record["remote_run_dir"])
        pid = int(record.get("pid") or 0)
        # alive = the PID exists AND is still ours (after a server restart PIDs get reused): prefer the
        # per-job token in the process environment, fall back to the command line for older records.
        token = record.get("job_token")
        own = "tr '\\0' ' ' < /proc/{pid}/cmdline 2>/dev/null | grep -qE 'brewery_ai|homebrew_ai'"
        if token:
            own = f"tr '\\0' '\n' < /proc/{pid}/environ 2>/dev/null | grep -qx 'BREWERY_JOB_ID={shlex.quote(str(token))}'"
        script = (
            f"cat {rd}/status.json 2>/dev/null || echo '{{}}'; echo '<<HB>>'; "
            f"if kill -0 {pid} 2>/dev/null && {own}; "
            f"then echo alive; else echo dead; fi; echo '<<HB>>'; "
            f"tail -n {int(log_lines)} {shlex.quote(record.get('remote_log') or record['remote_run_dir'] + '/train.log')} 2>/dev/null"
        )
        res = target.run(script, timeout=60)
        if not res.ok:
            raise RuntimeError(f"could not reach {target.label}: {(res.stderr or res.stdout).strip()[-300:]}")
        parts = res.stdout.split("<<HB>>")
        try:
            status = json.loads(parts[0].strip() or "{}") or None
        except ValueError:
            status = None
        alive = len(parts) > 1 and parts[1].strip() == "alive"
        log = parts[2].strip("\n") if len(parts) > 2 else ""
        return status, alive, log

    def rental_warnings(self) -> list[str]:
        """Budget breaches Brewery could not act on.

        Runs the cap check first, so the answer is never stale. An over-budget rental
        whose teardown failed keeps billing, so the breach has to be visible without
        reading a log file. The message lives on the rental record, which is what
        makes it survive a restart.
        """
        if getattr(self.project.state, "rentals", None):
            from brewery_ai.remote.rental import enforce_rental_budget

            try:  # the wall-clock budget cap is checked on every status poll
                enforce_rental_budget(self.project)
            except Exception:  # noqa: BLE001 - a status call must not fail because of the budget check
                pass
        out: list[str] = []
        for record in (getattr(self.project.state, "rentals", None) or []):
            msg = record.get("budget_error")
            if msg:
                out.append(str(msg))
        return out

    def status(self, job_id: str | None = None, log_lines: int = 15) -> dict[str, Any]:
        record = self.project.job(job_id)
        if record is None:
            raise KeyError("no training job yet" if job_id is None else f"unknown job {job_id}")
        target = self.target(record)
        if isinstance(target, SSHTarget):
            status, alive, log = self._remote_status(target, record, log_lines)
        else:
            run_dir = Path(record["run_dir"])
            status = read_status(run_dir)
            alive = _pid_alive(record.get("pid"), record.get("job_token"))
            log_path = Path(record.get("log") or run_dir / "train.log")
            log = ""
            if log_path.exists():
                with open(log_path, "rb") as fh:
                    fh.seek(0, 2)
                    size = fh.tell()
                    fh.seek(max(0, size - 6000))
                    log = "\n".join(fh.read().decode(errors="replace").splitlines()[-log_lines:])
        state = (status or {}).get("state", "queued")
        if state not in TERMINAL and not alive:
            state = "crashed" if status else ("cancelled" if record.get("chain_id") else "crashed")
        elif alive and state in TERMINAL:
            state = "queued"  # a relaunched worker has not written its own status.json yet
        status = dict(status or {})
        status["state"] = state
        status["alive"] = alive
        status["log_tail"] = log
        warnings = self.rental_warnings()
        if warnings:
            # An over-budget rental whose teardown failed keeps billing: say so out loud.
            status["rental_warning"] = "; ".join(warnings)
        status.pop("loss_history_full", None)
        if state == "crashed" and status and (status.get("stale") or not status.get("error")):
            # A host OOM kill or hard crash leaves status.json saying "training" with no error.
            # Record why the worker is gone so the file (and `brewery status`) is not stuck there.
            status["error"] = "the worker process exited without writing a final status (killed by the OS, e.g. host OOM, or crashed)"
            status["error_kind"] = "crashed"
            status["hint"] = "Run 'brewery retry' to resume from the latest checkpoint."
            if not isinstance(target, SSHTarget):
                try:
                    (Path(record["run_dir"]) / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
                except OSError:
                    pass
        if record.get("state") != state:
            self.project.update_job(record["job_id"], state=state)
        return status

    def has_checkpoint(self, record: dict[str, Any]) -> bool:
        """Is there a checkpoint to resume from (on whichever machine holds the run)?"""
        from brewery_ai.train.runner import latest_checkpoint

        target = self.target(record)
        if isinstance(target, SSHTarget):
            rd = shlex.quote(record["remote_run_dir"])
            # A marker alone is not a resumable checkpoint. Ask the remote host for a
            # marker with at least one recognized weights file (single or sharded).
            cmd = (
                f"find {rd}/checkpoints -mindepth 2 -maxdepth 2 -type f -name trainer_state.json "
                "-path '*/checkpoint-[0-9]*/*' -exec sh -c '"
                "for state do d=${state%/trainer_state.json}; "
                "if [ -s \"$d/adapter_model.safetensors\" ] || [ -s \"$d/model.safetensors\" ] || "
                "[ -s \"$d/model.safetensors.index.json\" ] || [ -s \"$d/pytorch_model.bin\" ] || "
                "[ -s \"$d/pytorch_model.bin.index.json\" ]; then "
                "if [ -s \"$d/optimizer.pt\" ] && [ -s \"$d/scheduler.pt\" ] && "
                "{ [ -s \"$d/rng_state.pth\" ] || [ -s \"$d/rng_state.pt\" ]; }; then echo yes; break; fi; fi; "
                "done' sh {} + 2>/dev/null | grep -q '^yes$' && echo yes || true"
            )
            res = target.run(cmd, timeout=30)
            return res.ok and res.stdout.strip() == "yes"
        return latest_checkpoint(Path(record["run_dir"]), require_training_state=True) is not None

    def preempted_jobs(self, *, max_retries: int = 3) -> list[dict[str, Any]]:
        """Crashed jobs that left a checkpoint and are still under the retry cap (spot resume)."""
        out = []
        for record in list(self.project.state.jobs):
            if record.get("state") in FINISHED and record.get("state") not in ("crashed", "stopped"):
                continue
            state = self.status(record["job_id"]).get("state") or ""  # refresh: a dead worker only shows up here
            retries = int(record.get("retries") or 0)
            if should_retry_preempted(state, self.has_checkpoint(record), retries, max_retries):
                out.append(record)
        return out

    def resume_preempted(self, job_id: str, *, max_retries: int = 3, on_event: Any = None) -> int:
        """Spot/preemptible resilience: relaunch a job that crashed (its instance was reclaimed)
        from the latest checkpoint, up to ``max_retries`` times in total. Returns the number of
        retries used by this call.

        The runner saves checkpoints (``save_steps`` + on SIGTERM) and ``brewery train --resume``
        continues from the newest, so a preempted job picks up where it stopped instead of
        restarting. The retry count lives on the job record (``retries``), so the cap holds across
        calls (``brewery retry``, the agent tool, or a supervisor); the relaunched record is folded
        back onto the original one so ``project.job(job_id)`` keeps pointing at the live process.
        """
        record = self.project.job(job_id)
        if record is None:
            raise KeyError(f"unknown job {job_id}")
        retries = int(record.get("retries") or 0)
        used = 0
        while retries < max_retries:
            state = self.status(job_id).get("state") or ""
            if not should_retry_preempted(state, self.has_checkpoint(record), retries, max_retries):
                break
            job = TrainJob.load(Path(record["run_dir"]) / "job.yaml")
            launched = self.launch_chain([job], resume=True) or []
            for new in launched:
                if new is record:
                    continue
                self.project.state.jobs[:] = [r for r in self.project.state.jobs if r is not new]
                record.update({k: v for k, v in new.items() if k != "retries"})
            retries += 1
            used += 1
            self.project.update_job(job_id, retries=retries, state="queued")
            if on_event:
                on_event(f"resumed {job_id} from its checkpoint after preemption ({retries}/{max_retries})")
        return used

    def stop(self, job_id: str | None = None) -> str:
        """Ask a job (and the rest of its chain) to save a checkpoint and stop.

        The STOP file works everywhere (Windows, several GPUs); single-GPU jobs also get SIGTERM so a
        stop is noticed even while the model is still loading.
        """
        record = self.project.job(job_id)
        if record is None:
            raise KeyError("no training job to stop")
        pid = int(record.get("pid") or 0)
        signal_too = pid and int(record.get("num_gpus") or 1) <= 1  # torchrun would SIGKILL workers mid-save
        chain = [j for j in self.project.state.jobs if record.get("chain_id") and j.get("chain_id") == record["chain_id"]] or [record]
        target = self.target(record)
        if isinstance(target, SSHTarget):
            cmd = "; ".join(f"touch {shlex.quote(j['remote_run_dir'] + '/' + STOP_FILE)} 2>/dev/null" for j in chain if j.get("remote_run_dir"))
            cmd += f"; test -d {shlex.quote(record['remote_run_dir'])}"
            if signal_too:
                cmd += f"; kill -TERM -- -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null; pkill -TERM -P {pid} 2>/dev/null; true"
            res = target.run(cmd, timeout=60)
            if not res.ok:
                raise RuntimeError(f"could not reach {target.label} to stop the job (it may still be running and billing): {(res.stderr or res.stdout).strip()[-300:]}")
        else:
            for j in chain:
                run_dir = Path(j["run_dir"])
                if run_dir.is_dir():
                    (run_dir / STOP_FILE).touch()
            if signal_too and sys.platform != "win32":
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                except (OSError, ProcessLookupError):
                    pass
        self.project.update_job(record["job_id"], state="stopping")
        return record["job_id"]

    def adopt_server(self, target: SSHTarget, root: str) -> list[str]:
        """Re-point job records at ``target`` when their run folders live there.

        Rented pods often come back with a new IP/port after a restart; without this, status, fetch and
        packaging for existing jobs would keep dialling the old address.
        """
        ids = [j["job_id"] for j in self.project.state.jobs if (j.get("target_spec") or {}).get("kind") in ("ssh", "rental")]
        if not ids:
            return []
        script = "; ".join(f"[ -d {shlex.quote(root + '/runs/' + jid)} ] && echo {shlex.quote(jid)}" for jid in ids) + "; true"
        res = target.run(script, timeout=60)
        found = set(res.stdout.splitlines()) if res.ok else set()
        spec = target.to_dict()
        moved = []
        for j in self.project.state.jobs:
            if j["job_id"] in found and j.get("target_spec") != spec:
                old = j.get("target_spec") or {}
                new_spec = spec
                if old.get("kind") == "rental":
                    # keep the spending cap and the instance identity; only the address changed
                    new_spec = {**old, **spec, "kind": "rental"}
                j.update(target_spec=new_spec, target=target.label, remote_root=root, remote_run_dir=f"{root}/runs/{j['job_id']}")
                if j.get("remote_log"):
                    j["remote_log"] = f"{root}/runs/{j['remote_log'].rsplit('/', 1)[-1]}"
                moved.append(j["job_id"])
        if moved:
            self.project.save()
        return moved

    # -- results -------------------------------------------------------------

    def fetch(self, job_id: str | None = None, what: str = "final") -> Path:
        """Copy ``what`` (e.g. ``final``, ``samples``, ``results.json``) from the run to this computer."""
        record = self.project.job(job_id)
        if record is None:
            raise KeyError("no training job")
        local = Path(record["run_dir"]) / what
        target = self.target(record)
        if isinstance(target, SSHTarget):
            target.get(f"{record['remote_run_dir']}/{what}", local)
        return local

    def put_file(self, job_id: str | None, local_file: Path, name: str) -> None:
        """Place a file into the run folder (on whichever machine holds the run)."""
        record = self.project.job(job_id)
        if record is None:
            raise KeyError("no training job")
        target = self.target(record)
        if isinstance(target, SSHTarget):
            target.put(local_file, f"{record['remote_run_dir']}/{name}")
        else:
            dest = Path(record["run_dir"]) / name
            if local_file.resolve() != dest.resolve():
                shutil.copy2(local_file, dest)

    def run_worker(self, job_id: str | None, args: list[str], *, stdin: str | None = None, timeout: float = 3600, ok_codes: tuple[int, ...] = (0,)) -> str:
        """Run ``python -m brewery_ai <args>`` inside the run folder on the job's machine.

        ``ok_codes`` whitelists extra exit codes that are not failures: `brewery eval run` exits 2
        when the eval gate fails, and the caller still wants the summary the worker printed.
        """
        record = self.project.job(job_id)
        if record is None:
            raise KeyError("no training job")
        target = self.target(record)
        if isinstance(target, SSHTarget):
            root = record.get("remote_root") or self.project.state.compute.remote_root or ""
            prefix = bootstrap.worker_prefix(root, bootstrap.sync_worker(target, root))
            secret = "IFS= read -r HF_TOKEN; export HF_TOKEN; [ -n \"$HF_TOKEN\" ] || unset HF_TOKEN; "
            cmd = f"cd {shlex.quote(record['remote_run_dir'])} && {secret}{prefix} " + " ".join(shlex.quote(a) for a in args)
            res = target.run(cmd, input=(stdin or "") + "\n", timeout=timeout)
        else:
            env = dict(os.environ, PYTHONUTF8="1")
            if stdin:
                env["HF_TOKEN"] = stdin
            proc = subprocess.run([sys.executable, "-m", "brewery_ai", *args], cwd=record["run_dir"], capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
            res = type("R", (), {"ok": proc.returncode == 0, "stdout": proc.stdout, "stderr": proc.stderr, "code": proc.returncode})()
        if not res.ok and getattr(res, "code", None) not in ok_codes:
            tail = (res.stderr or res.stdout).strip().splitlines()[-20:]
            raise RuntimeError(f"`brewery {' '.join(args[:2])}` failed on {target.label}:\n" + "\n".join(tail))
        return res.stdout
