"""Where commands run: this machine, or a GPU server over SSH.

Both targets expose the same small surface (``run``, ``put``, ``get``) so the
job manager does not care where training happens. File transfer streams a
tar archive through the SSH connection, which works with any SSH server that
allows commands (no rsync or SFTP needed on the remote side).
"""

from __future__ import annotations

import contextlib
import inspect
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import uuid4

from brewery_ai.remote.sshutil import SSHSpec, check_option, validate_spec


@dataclass
class RunResult:
    code: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.code == 0

    def raise_for_error(self, what: str = "command") -> RunResult:
        if self.code != 0:
            tail = (self.stderr or self.stdout).strip().splitlines()[-15:]
            raise RuntimeError(f"{what} failed (exit {self.code}):\n" + "\n".join(tail))
        return self


def _tar_filter_kwargs() -> dict:
    """Use tar's data filter only on Python builds that support the argument."""
    return {"filter": "data"} if "filter" in inspect.signature(tarfile.TarFile.extract).parameters else {}


def _remote_location(remote: str) -> tuple[str, str, str]:
    """Return a safe remote destination, parent, and basename."""
    if not isinstance(remote, str) or not remote or "\x00" in remote or any(ord(c) < 32 for c in remote):
        raise ValueError(f"unsafe remote path {remote!r}")
    dest = remote.rstrip("/")
    parts = dest.split("/")
    if (not dest or dest in ("~", "~/") or any(part in (".", "..") for part in parts)
            or "" in parts[1:]):
        raise ValueError(f"unsafe remote path {remote!r}")
    name = parts[-1]
    if name in ("", ".", "..", "~"):
        raise ValueError(f"unsafe remote basename {name!r}")
    parent = dest.rsplit("/", 1)[0] if "/" in dest else "."
    return dest, parent or "/", name


def _validate_archive_member(member: tarfile.TarInfo, staging: Path, expected_name: str) -> None:
    """Allow only regular files/directories below the requested remote basename."""
    name = member.name
    parts = PurePosixPath(name).parts
    if (not name or name.startswith("/") or "\\" in name or "\x00" in name
            or any(part in (".", "..") for part in parts) or not parts or parts[0] != expected_name):
        raise tarfile.TarError(f"unsafe archive member {name!r}")
    if member.issym() or member.islnk() or member.isdev() or member.isfifo() or not (member.isreg() or member.isdir()):
        raise tarfile.TarError(f"unsafe archive member type for {name!r}")
    root = staging.resolve()
    destination = (staging / Path(*parts)).resolve()
    if destination != root and root not in destination.parents:
        raise tarfile.TarError(f"archive member escapes staging directory: {name!r}")


def _extract_member(tf: tarfile.TarFile, member: tarfile.TarInfo, staging: Path, expected_name: str) -> None:
    _validate_archive_member(member, staging, expected_name)
    # Python 3.10 has no filter argument on some supported builds. Manual validation
    # above is mandatory there; newer Pythons additionally apply the data filter.
    if _tar_filter_kwargs():
        tf.extract(member, str(staging), **_tar_filter_kwargs())
    else:
        tf.extract(member, str(staging))


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _install_fetched(fetched: Path, local: Path) -> None:
    """Install a completed download with rollback, never merging into stale files."""
    backup: Path | None = None
    moved = False
    try:
        if local.exists() or local.is_symlink():
            backup = local.parent / f".backup-{local.name}-{uuid4().hex}"
            local.rename(backup)
            moved = True
        fetched.rename(local)
    except BaseException:
        if moved and backup is not None and not (local.exists() or local.is_symlink()):
            backup.rename(local)
        raise
    if backup is not None:
        with contextlib.suppress(OSError):
            _remove_path(backup)


def _local_shell(cmd: str) -> str | list[str]:
    if sys.platform == "win32":
        return cmd  # subprocess uses the Windows system shell, without an extra shell dependency.
    shell = shutil.which("bash")
    if shell:
        return [shell, "-lc", cmd]
    shell = shutil.which("sh")
    if not shell:
        raise RuntimeError("Local shell commands require Bash or sh.")
    return [shell, "-c", cmd]


class LocalTarget:
    kind = "local"

    def __init__(self, label: str = "this computer"):
        self.label = label

    def run(self, cmd: str, *, timeout: float | None = 600, input: str | None = None) -> RunResult:
        shell = _local_shell(cmd)
        proc = subprocess.run(shell, shell=isinstance(shell, str), capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, input=input, env=dict(os.environ, PYTHONUTF8="1"),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0)
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def stream(self, cmd: str, on_line: Callable[[str], None], *, input: str | None = None) -> int:
        shell = _local_shell(cmd)
        proc = subprocess.Popen(shell, shell=isinstance(shell, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.PIPE if input else None, text=True, encoding="utf-8", errors="replace",
                                env=dict(os.environ, PYTHONUTF8="1"),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0)
        if input and proc.stdin:
            proc.stdin.write(input)
            proc.stdin.close()
        assert proc.stdout is not None
        for line in proc.stdout:
            on_line(line.rstrip("\n"))
        return proc.wait()

    def put(self, local: str | Path, remote: str) -> None:
        local, dest = Path(local), Path(os.path.expanduser(remote))
        if local.resolve() == dest.resolve():
            return
        if local.is_dir():
            shutil.copytree(local, dest, dirs_exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, dest)

    def get(self, remote: str, local: str | Path) -> None:
        self.put(Path(os.path.expanduser(remote)), str(local))

    def to_dict(self) -> dict:
        return {"kind": "local", "label": self.label}


class SSHTarget:
    kind = "ssh"

    def __init__(self, spec: SSHSpec, connect_timeout: int = 15):
        validate_spec(spec)
        self.spec = spec
        self.connect_timeout = connect_timeout
        self.label = spec.label

    def _base(self) -> list[str]:
        if not shutil.which("ssh"):
            raise RuntimeError("the 'ssh' command was not found; install OpenSSH")
        args = [
            "ssh",
            "-p", str(self.spec.port),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes" if self.spec.strict_host_key else "StrictHostKeyChecking=accept-new",
            "-o", f"ConnectTimeout={self.connect_timeout}",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=6",
        ]
        if self.spec.key:
            args += ["-i", os.path.expanduser(self.spec.key), "-o", "IdentitiesOnly=yes"]
        for opt in self.spec.options:
            opt = check_option(opt)
            key, _, value = opt.partition("=")
            if key.lower() == "userknownhostsfile":
                value = Path(value).expanduser().as_posix() if value != "/dev/null" else value
                value = value.replace("\\", "\\\\").replace('"', '\\"')
                opt = f'{key}="{value}"'
            args += ["-o", opt]
        args.append(f"{self.spec.user}@{self.spec.host}")
        return args

    def _wrap(self, cmd: str) -> str:
        return "bash -lc " + shlex.quote(cmd)

    def run(self, cmd: str, *, timeout: float | None = 600, input: str | None = None) -> RunResult:
        try:
            proc = subprocess.run(self._base() + [self._wrap(cmd)], capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=timeout, input=input)
        except subprocess.TimeoutExpired:
            return RunResult(124, "", f"timed out after {timeout}s")
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def stream(self, cmd: str, on_line: Callable[[str], None], *, input: str | None = None,
               timeout: float | None = None) -> int:
        proc = subprocess.Popen(
            self._base() + [self._wrap(cmd)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", start_new_session=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        errors: list[BaseException] = []

        def read_output() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    on_line(line.rstrip("\n"))
            except BaseException as exc:  # noqa: BLE001 - propagate callback/reader errors to the caller
                errors.append(exc)
                _kill_process_group(proc)

        def write_input() -> None:
            assert proc.stdin is not None
            try:
                if input:
                    proc.stdin.write(input)
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                # The remote may close stdin after producing its result; wait() reports
                # the actual exit status in that case.
                pass

        reader = threading.Thread(target=read_output, daemon=True, name="ssh-stream-reader")
        writer = threading.Thread(target=write_input, daemon=True, name="ssh-stream-writer")
        reader.start()
        writer.start()
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=5)
            with contextlib.suppress(OSError, ValueError):
                proc.stdout.close()
            reader.join(timeout=5)
            writer.join(timeout=5)
            raise TimeoutError(f"ssh stream timed out after {timeout}s") from None
        reader.join(timeout=5)
        writer.join(timeout=5)
        if reader.is_alive() or writer.is_alive():
            with contextlib.suppress(OSError, ValueError):
                proc.stdout.close()
                proc.stdin.close()
            reader.join(timeout=1)
            writer.join(timeout=1)
        if errors:
            raise errors[0]
        if reader.is_alive() or writer.is_alive():
            raise RuntimeError("ssh stream did not drain its input/output threads")
        return code

    def put(self, local: str | Path, remote: str, *, timeout: float | None = None) -> None:
        """Copy a file or directory to ``remote`` with a cancellable deadline."""
        local = Path(local)
        _dest, parent, name = _remote_location(remote)
        cmd = f"mkdir -p -- {_q(parent)} && tar xzf - -C {_q(parent)}"
        proc = subprocess.Popen(
            self._base() + [self._wrap(cmd)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, start_new_session=True,
        )
        assert proc.stdin is not None and proc.stderr is not None
        err, drain = _drain(proc.stderr)
        timed_out = threading.Event()
        timer = _start_timeout_timer(proc, timeout, timed_out)
        try:
            try:
                with tarfile.open(fileobj=proc.stdin, mode="w|gz") as tf:
                    tf.add(str(local), arcname=name, filter=_skip_junk)
            except BrokenPipeError:
                pass  # the remote side stopped reading; its error output below says why
            except BaseException:
                _kill_process_group(proc)
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
                raise
            finally:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdin.close()
            code = proc.wait()
        finally:
            if timer is not None:
                timer.cancel()
        drain.join(timeout=30)
        if timed_out.is_set():
            raise TimeoutError(f"upload to {self.label}:{remote} timed out after {timeout}s") from None
        if code != 0:
            raise RuntimeError(f"upload to {self.label}:{remote} failed (exit {code}): {_tail(err)}")

    def get(self, remote: str, local: str | Path, *, timeout: float | None = None) -> None:
        """Copy a remote file/dir through a validated, staged, cancellable archive."""
        local = Path(local)
        if not str(local) or local.name in ("", ".", ".."):
            raise ValueError(f"unsafe local destination {str(local)!r}")
        _src, parent, name = _remote_location(remote)
        cmd = f"tar czf - -C {_q(parent)} -- {_q(name)}"
        local.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".incoming-{name}-", dir=local.parent))
        proc: subprocess.Popen | None = None
        timer: threading.Timer | None = None
        timed_out = threading.Event()
        try:
            proc = subprocess.Popen(
                self._base() + [self._wrap(cmd)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                start_new_session=True,
            )
            assert proc.stdout is not None and proc.stderr is not None
            err, drain = _drain(proc.stderr)
            timer = _start_timeout_timer(proc, timeout, timed_out)
            read_error: Exception | None = None
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
                    for member in tf:
                        _extract_member(tf, member, staging, name)
            except (tarfile.TarError, OSError, EOFError) as exc:
                read_error = exc  # usually an empty stream because the remote tar failed
                _kill_process_group(proc)
            finally:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdout.read()
            code = proc.wait()
            drain.join(timeout=30)
            if timed_out.is_set():
                raise TimeoutError(f"download of {self.label}:{remote} timed out after {timeout}s") from None
            if code != 0 or read_error is not None:
                why = _tail(err) if code != 0 else f"{type(read_error).__name__}: {read_error}"
                raise RuntimeError(f"download of {self.label}:{remote} failed (exit {code}): {why}")
            fetched = staging / name
            if not fetched.exists() and not fetched.is_symlink():
                raise RuntimeError(f"download of {self.label}:{remote} failed: archive did not contain {name!r}")
            root = staging.resolve()
            if root not in fetched.resolve().parents:
                raise RuntimeError(f"download of {self.label}:{remote} failed: fetched path escapes staging")
            _install_fetched(fetched, local)
        finally:
            if timer is not None:
                timer.cancel()
            if proc is not None and proc.poll() is None:
                _kill_process_group(proc)
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
            shutil.rmtree(staging, ignore_errors=True)

    def test(self, *, timeout: float | None = None) -> RunResult:
        limit = self.connect_timeout + 15
        return self.run("echo brewery-ok && uname -sm", timeout=limit if timeout is None else min(timeout, limit))

    def to_dict(self) -> dict:
        return {"kind": "ssh", "label": self.label, **self.spec.to_dict()}


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Kill the SSH client's whole local process group, not just its parent process."""
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    with contextlib.suppress(OSError):
        proc.kill()


def _start_timeout_timer(proc: subprocess.Popen, timeout: float | None, timed_out: threading.Event) -> threading.Timer | None:
    if timeout is None:
        return None

    def expire() -> None:
        if proc.poll() is None:
            timed_out.set()
            _kill_process_group(proc)

    timer = threading.Timer(max(0.0, float(timeout)), expire)
    timer.daemon = True
    timer.start()
    return timer


def _drain(stream) -> tuple[list[bytes], threading.Thread]:
    """Read ``stream`` to the end in the background so a chatty remote can never block the transfer."""
    sink: list[bytes] = []
    thread = threading.Thread(target=lambda: sink.append(stream.read()), daemon=True)
    thread.start()
    return sink, thread


def _tail(chunks: list[bytes]) -> str:
    text = b"".join(chunks).decode(errors="replace").strip()
    return text[-500:] or "no error output"


def _q(path: str) -> str:
    """Quote a remote path but keep a leading ``~/`` expandable."""
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    if path == "~":
        return '"$HOME"'
    return shlex.quote(path)


def _skip_junk(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = info.name.split("/")
    if any(p in ("__pycache__", ".pytest_cache", ".git") for p in parts) or info.name.endswith((".pyc", ".pyo")):
        return None
    return info


def target_from_dict(data: dict) -> LocalTarget | SSHTarget:
    kind = data.get("kind")
    if kind == "ssh":
        spec = SSHSpec(
            host=data["host"], user=data.get("user", "root"), port=int(data.get("port", 22)), key=data.get("key"),
            options=list(data.get("options", [])), provider=data.get("provider"),
        )
        return SSHTarget(spec)
    if kind == "rental":
        # A rental is an SSH box under a spending cap; restoring it must not fall back
        # to a local target, or the job would train on the laptop instead of the pod.
        from brewery_ai.remote.rental import rental_from_dict

        return rental_from_dict(data)
    if kind in (None, "local"):
        return LocalTarget(data.get("label", "this computer"))
    raise ValueError(f"unknown target kind {kind!r}")


def python_executable() -> str:
    return sys.executable
