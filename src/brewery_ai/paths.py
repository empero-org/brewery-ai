"""Filesystem locations used by the control plane."""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PROJECT_FILE = "brewery.yaml"
LOCK_FILE = ".brewery.lock"  # advisory lock guarding writes to brewery.yaml
SESSION_DIR = ".brewery"
# Brewery was called Homebrew until 0.2.0; projects and settings made then are picked up and renamed.
LEGACY_PROJECT_FILE = "homebrew.yaml"
LEGACY_SESSION_DIR = ".homebrew"


def config_dir() -> Path:
    """Per-user config directory (settings, credentials)."""
    override = os.environ.get("BREWERY_AI_HOME") or os.environ.get("HOMEBREW_AI_HOME")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    path, legacy = base / "brewery-ai", base / "homebrew-ai"
    if not path.exists() and legacy.is_dir():
        try:
            legacy.rename(path)  # keep the guiding-AI setup and keys from the Homebrew days
        except OSError:
            return legacy
    return path


def migrate_project(root: Path) -> None:
    """Rename a Homebrew-era project (homebrew.yaml, .homebrew/) to Brewery's names."""
    old, new = root / LEGACY_PROJECT_FILE, root / PROJECT_FILE
    if old.is_file() and not new.exists():
        old.rename(new)
    old_dir, new_dir = root / LEGACY_SESSION_DIR, root / SESSION_DIR
    if old_dir.is_dir() and not new_dir.exists():
        old_dir.rename(new_dir)


def find_project_root(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` looking for a ``brewery.yaml`` (or a Homebrew-era ``homebrew.yaml``)."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / PROJECT_FILE).is_file() or (candidate / LEGACY_PROJECT_FILE).is_file():
            return candidate
    return None


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    """Write a file atomically and fsync both the file and its parent directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    try:
        with tmp.open("w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(target)
        try:
            dir_fd = os.open(target.parent, os.O_RDONLY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def resolve_data_file(job: Any, run_dir: str | Path) -> Path | None:
    """Resolve ``job.data.train`` the same way for estimate, preview, training and staging.

    Relative paths are checked in the run directory, then the enclosing project root,
    then the current working directory. Absolute paths are used as-is.
    """
    data = getattr(job, "data", None)
    rel = getattr(data, "train", None)
    if not rel:
        return None
    path = Path(rel).expanduser()
    if path.is_absolute():
        return path if path.is_file() else None
    run = Path(run_dir)
    candidates = [run / path]
    root = find_project_root(run)
    if root is not None:
        candidates.append(root / path)
    candidates.append(Path.cwd() / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        try:
            path.chmod(0o700)
        except OSError:
            pass
    return path


def _replace_with_retry(src: Path, dst: Path, attempts: int = 40, delay: float = 0.025) -> None:
    """os.replace that tolerates Windows sharing violations.

    On Windows a reader that has the file open (the control plane polling status.json, or another
    Brewery process reading brewery.yaml) blocks the replace with PermissionError until it closes.
    Readers hold the file for microseconds, so a short retry loop turns a spurious crash into a tiny delay.
    """
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def write_private_file(path: Path, text: str) -> None:
    """Write a file only the current user can read (API keys live here)."""
    ensure_private_dir(path.parent)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    _replace_with_retry(tmp, path)


class FileLock:
    """A cross-process advisory lock on a file, re-entrant within one thread.

    POSIX uses fcntl.flock; Windows uses msvcrt.locking on the first byte. The lock is released
    when the process exits (the OS drops it), so a crash cannot leave a stale lock behind.
    """
    _held: dict[tuple[str, int], int] = {}  # (lock path, thread id) -> recursion depth (guarded by _mu)
    _acquiring: dict[str, threading.Lock] = {}  # per-path mutex so one thread waits for another, not the file
    _mu = threading.Lock()

    def __init__(self, path: Path, timeout: float = 10.0, poll: float = 0.02):
        self.path = Path(path)
        self.timeout = timeout
        self.poll = poll
        self._fh: Any = None
        self._busy: Any = None
        self._key = str(self.path.resolve())

    def acquire(self) -> None:
        me = (self._key, threading.get_ident())
        with FileLock._mu:
            depth = FileLock._held.get(me, 0)
            if depth:
                FileLock._held[me] = depth + 1  # re-entrant: this thread already holds it
                return
            busy = FileLock._acquiring.setdefault(self._key, threading.Lock())
        # another thread may hold this lock file: wait for it (a per-path mutex, so other files are not blocked)
        if not busy.acquire(timeout=self.timeout):
            raise TimeoutError(f"timed out waiting for {self.path} (another Brewery thread is holding it)")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.path, "a+b")
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    self._try_lock(fh)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        fh.close()
                        raise TimeoutError(f"timed out waiting for {self.path} (another Brewery process is holding it)") from None
                    time.sleep(self.poll)
            self._fh = fh
            self._busy = busy
            with FileLock._mu:
                FileLock._held[me] = 1
        except BaseException:
            busy.release()  # the file lock was not taken: let the next waiter try
            raise

    def release(self) -> None:
        me = (self._key, threading.get_ident())
        with FileLock._mu:
            depth = FileLock._held.get(me, 0)
            if depth > 1:
                FileLock._held[me] = depth - 1
                return
            if not depth:
                return  # not held by this thread: nothing to do
            FileLock._held.pop(me, None)
        try:
            if self._fh is not None:
                try:
                    self._unlock(self._fh)
                finally:
                    self._fh.close()
                    self._fh = None
        finally:
            busy, self._busy = self._busy, None
            if busy is not None:
                busy.release()
    @staticmethod
    def _try_lock(fh: Any) -> None:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock(fh: Any) -> None:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


@contextmanager
def project_lock(root: Path, timeout: float = 10.0):
    """Exclusive lock on a project folder (brewery.yaml writers take this)."""
    with FileLock(Path(root) / LOCK_FILE, timeout=timeout):
        yield

