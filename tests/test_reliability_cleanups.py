"""Reliability cleanups: shared pid check, corrupt-credentials rotation, gallery timeout, status retry."""

import os
import pathlib

from brewery_ai import settings  # type: ignore[attr-defined]
from brewery_ai.jobs import manager  # type: ignore[attr-defined]
from brewery_ai.train import status as status_mod  # type: ignore[attr-defined]


def test_pid_alive_checks_token_and_cmdline():
    me = os.getpid()
    assert status_mod.pid_alive(me) is True
    assert status_mod.pid_alive(me, token="definitely-not-set") is False
    assert status_mod.pid_alive(me, cmdline="python") is True
    assert status_mod.pid_alive(me, cmdline="no-such-binary-xyz") is False
    assert status_mod.pid_alive("not-a-pid") is False


def test_manager_pid_alive_delegates_to_status(monkeypatch):
    calls = {}

    def fake(pid, token=None, cmdline=None):
        calls["args"] = (pid, token, cmdline)
        return True

    monkeypatch.setattr(status_mod, "pid_alive", fake)
    assert manager._pid_alive(1234, token="tok") is True
    assert calls["args"] == (1234, "tok", None)
    assert manager._pid_alive(1234) is True
    assert calls["args"] == (1234, None, ("brewery_ai", "homebrew_ai"))
    assert manager._pid_alive(None) is False


def test_corrupt_credentials_file_is_moved_aside(monkeypatch, tmp_path):
    path = tmp_path / "credentials.yaml"
    path.write_text("api_keys: [unclosed\n", encoding="utf-8")
    monkeypatch.setattr(settings, "credentials_path", lambda: path)
    assert settings._load_credentials() == {}
    assert not path.exists()
    assert (tmp_path / "credentials.yaml.corrupt").exists()
    assert settings._load_credentials() == {}


def test_gallery_handler_has_a_connection_timeout():
    import inspect

    from brewery_ai.ui import gallery

    assert "timeout = 30" in inspect.getsource(gallery)


def test_status_flush_retries_a_sharing_violation(monkeypatch, tmp_path):
    writer = status_mod.StatusWriter(tmp_path)
    calls = {"n": 0}
    original = pathlib.Path.write_text

    def flaky(self, data, *args, **kwargs):
        if self.name.endswith(".tmp"):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError("sharing violation")
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "write_text", flaky)
    writer.set(state="training")
    assert calls["n"] == 2
    assert (tmp_path / "status.json").exists()
