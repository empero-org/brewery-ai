"""SSHTarget end-to-end against a fake ``ssh`` that runs commands locally (no server needed)."""

import io
import os
import stat
import sys
import tarfile

import pytest

from brewery_ai.remote.sshutil import SSHSpec
from brewery_ai.remote.target import SSHTarget

FAKE_SSH = """#!/usr/bin/env python3
import subprocess, sys
args = sys.argv[1:]
# skip options (with their values) and the user@host argument; the last argument is the command
skip_value = {"-p", "-o", "-i", "-l", "-L", "-R", "-D", "-J", "-F"}
rest, i = [], 0
while i < len(args):
    a = args[i]
    if a in skip_value:
        i += 2
        continue
    if a.startswith("-"):
        i += 1
        continue
    rest.append(a)
    i += 1
cmd = rest[-1]
sys.exit(subprocess.call(["bash", "-c", cmd]))
"""


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch):
    if sys.platform == "win32":
        # the fixture drops a Unix shebang script named `ssh` on PATH and shells commands through
        # `bash -c`; Windows neither executes it nor has bash, so the real OpenSSH runs and hits a
        # local ssh_config. SSHTarget itself is cross-platform (it ssh's to a Linux remote) - only
        # this end-to-end fake-ssh harness is Unix-only, so skip it rather than fail confusingly.
        pytest.skip("fake-ssh harness is Unix-only (shebang script + bash); SSHTarget works cross-platform")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "ssh"
    exe.write_text(FAKE_SSH.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    return SSHTarget(SSHSpec(host="example.invalid", port=2222))


def test_run_put_get_roundtrip(fake_ssh, tmp_path):
    t = fake_ssh
    assert t.test().ok
    res = t.run("echo hi; echo err >&2; exit 3")
    assert res.code == 3 and res.stdout.strip() == "hi" and "err" in res.stderr
    src = tmp_path / "pkg"
    (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("A")
    (src / "sub" / "b.txt").write_text("B")
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "x.pyc").write_text("junk")
    remote_root = tmp_path / "remote" / "deep"
    t.put(src, f"{remote_root}/pkg")
    assert (remote_root / "pkg" / "sub" / "b.txt").read_text() == "B"
    assert not (remote_root / "pkg" / "__pycache__").exists()
    t.put(src / "a.txt", "~/work/a.txt")  # ~ expands on the remote side
    assert (tmp_path / "home" / "work" / "a.txt").read_text() == "A"
    back = tmp_path / "back"
    t.get(f"{remote_root}/pkg", back)
    assert (back / "sub" / "b.txt").read_text() == "B"
    t.get(f"{remote_root}/pkg/a.txt", tmp_path / "single.txt")
    assert (tmp_path / "single.txt").read_text() == "A"


def test_errors_carry_the_remote_reason(fake_ssh, tmp_path):
    with pytest.raises(RuntimeError, match="download of .* failed"):
        fake_ssh.get(f"{tmp_path}/does-not-exist", tmp_path / "x")
    assert not any(p.name.startswith(".incoming-") for p in tmp_path.iterdir())
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(RuntimeError, match="upload to .* failed"):
        fake_ssh.put(blocker, f"{blocker}/inside/target")  # parent is a file: mkdir fails remotely


@pytest.mark.parametrize("remote", ["", "/", ".", "..", "../escape", "safe/../../escape", "safe//bad", "~/"])
def test_unsafe_remote_paths_are_rejected(fake_ssh, tmp_path, remote):
    source = tmp_path / "source.txt"
    source.write_text("x")
    with pytest.raises(ValueError):
        fake_ssh.put(source, remote)
    with pytest.raises(ValueError):
        fake_ssh.get(remote, tmp_path / "destination")


@pytest.mark.parametrize("kind", ["traversal", "symlink"])
def test_malicious_archives_cannot_replace_local_files(fake_ssh, tmp_path, monkeypatch, kind):
    archive = tmp_path / f"malicious-{kind}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        if kind == "traversal":
            data = b"new"
            info = tarfile.TarInfo("pkg/new.txt")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
            evil = tarfile.TarInfo("../escape")
            evil.size = 1
            tf.addfile(evil, io.BytesIO(b"x"))
        else:
            link = tarfile.TarInfo("pkg/link")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../escape"
            tf.addfile(link)
    emitter = tmp_path / "emit_archive.py"
    emitter.write_text(f"import pathlib, sys\nsys.stdout.buffer.write(pathlib.Path({str(archive)!r}).read_bytes())\n")
    monkeypatch.setattr(fake_ssh, "_base", lambda: [sys.executable, str(emitter)])
    local = tmp_path / "local"
    local.mkdir()
    (local / "keep.txt").write_text("keep")
    with pytest.raises(RuntimeError, match="download of .* failed"):
        fake_ssh.get("remote/pkg", local)
    assert (local / "keep.txt").read_text() == "keep"
    assert not (local / "new.txt").exists()
    assert not (tmp_path / "escape").exists()
    assert not any(p.name.startswith(".incoming-") for p in tmp_path.iterdir())


def test_directory_download_replaces_instead_of_merging(fake_ssh, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "new.txt").write_text("new")
    remote = tmp_path / "remote" / "pkg"
    fake_ssh.put(source, str(remote))
    local = tmp_path / "local"
    local.mkdir()
    (local / "stale.txt").write_text("stale")
    fake_ssh.get(str(remote), local)
    assert (local / "new.txt").read_text() == "new"
    assert not (local / "stale.txt").exists()


def test_stream_timeout_kills_the_process(fake_ssh, monkeypatch):
    monkeypatch.setattr(
        fake_ssh, "_base", lambda: [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    lines = []
    with pytest.raises(TimeoutError, match="timed out"):
        fake_ssh.stream("ignored", lines.append, timeout=0.05)
    assert lines == []


def test_stream_still_forwards_lines(fake_ssh):
    lines = []
    assert fake_ssh.stream("printf 'one\\ntwo\\n'", lines.append) == 0
    assert lines == ["one", "two"]


def test_put_timeout_kills_the_process(fake_ssh, monkeypatch, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("data")
    monkeypatch.setattr(
        fake_ssh, "_base", lambda: [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    with pytest.raises(TimeoutError, match="timed out"):
        fake_ssh.put(source, "remote/source.txt", timeout=0.05)


def test_get_timeout_kills_the_process_and_cleans_staging(fake_ssh, monkeypatch, tmp_path):
    monkeypatch.setattr(
        fake_ssh, "_base", lambda: [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    local = tmp_path / "local"
    with pytest.raises(TimeoutError, match="timed out"):
        fake_ssh.get("remote/pkg", local, timeout=0.05)
    assert not local.exists()
    assert not any(p.name.startswith(".incoming-") for p in tmp_path.iterdir())
