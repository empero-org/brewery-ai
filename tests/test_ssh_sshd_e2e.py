"""Real OpenSSH end-to-end test: a throwaway sshd on localhost driven through SSHTarget.

The fake-ssh tests cover the same code paths without a server; this one proves the real ssh
client invocation (keys, quoting, put/get) against an actual sshd. It runs on Linux only
(the CI runners have sshd and ssh-keygen) and skips everywhere else.
"""

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from brewery_ai.remote.sshutil import SSHSpec
from brewery_ai.remote.target import SSHTarget


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def sshd(tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("the sshd end-to-end test runs on Linux only")
    sshd_bin = shutil.which("sshd") or ("/usr/sbin/sshd" if Path("/usr/sbin/sshd").exists() else None)
    if not sshd_bin or not shutil.which("ssh") or not shutil.which("ssh-keygen"):
        pytest.skip("sshd, ssh and ssh-keygen are needed for the real-server test")
    host_key = tmp_path / "host_ed25519"
    client_key = tmp_path / "client_ed25519"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(host_key)], check=True)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(client_key)], check=True)
    auth_keys = tmp_path / "authorized_keys"
    auth_keys.write_text((tmp_path / "client_ed25519.pub").read_text(encoding="utf-8"), encoding="utf-8")
    auth_keys.chmod(0o600)
    port = _free_port()
    config = tmp_path / "sshd_config"
    config.write_text(chr(10).join([
        f"Port {port}",
        "ListenAddress 127.0.0.1",
        f"HostKey {host_key}",
        f"AuthorizedKeysFile {auth_keys}",
        f"PidFile {tmp_path / 'sshd.pid'}",
        "StrictModes no",
        "UsePAM no",
        "PasswordAuthentication no",
        "PubkeyAuthentication yes",
        "AllowTcpForwarding no",
        "Subsystem sftp internal-sftp",
    ]) + chr(10), encoding="utf-8")
    proc = subprocess.Popen([sshd_bin, "-D", "-e", "-f", str(config)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            if proc.poll() is not None:
                pytest.skip("sshd exited early: " + proc.stdout.read().decode("utf-8", "replace")[:400])
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.skip("sshd did not start listening in time")
    yield port, client_key
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def test_sshd_roundtrip(sshd, tmp_path, monkeypatch):
    port, client_key = sshd
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "root"
    # ssh expands ~ from the passwd entry, not $HOME, so point it at the temp known_hosts explicitly
    known_hosts = home / ".ssh" / "known_hosts"
    target = SSHTarget(SSHSpec(host="127.0.0.1", user=user, port=port, key=str(client_key),
                               options=[f"UserKnownHostsFile={known_hosts}"]))
    assert target.test().ok
    res = target.run("echo hi; exit 3")
    assert res.code == 3 and res.stdout.strip() == "hi"
    src = tmp_path / "pkg"
    (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("A", encoding="utf-8")
    (src / "sub" / "b.txt").write_text("B", encoding="utf-8")
    remote_root = tmp_path / "remote" / "deep"
    target.put(src, f"{remote_root}/pkg")
    assert (remote_root / "pkg" / "sub" / "b.txt").read_text(encoding="utf-8") == "B"
    back = tmp_path / "back"
    target.get(f"{remote_root}/pkg", back)
    assert (back / "sub" / "b.txt").read_text(encoding="utf-8") == "B"
    target.get(f"{remote_root}/pkg/a.txt", tmp_path / "single.txt")
    assert (tmp_path / "single.txt").read_text(encoding="utf-8") == "A"
