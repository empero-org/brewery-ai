"""Desktop notifications: platform command selection and failure tolerance.""" 
 
from brewery_ai.ui import notify as n  # type: ignore[attr-defined]


def test_command_uses_notify_send_on_linux(monkeypatch): 
    monkeypatch.setattr(n.sys, "platform", "linux") 
    monkeypatch.setattr(n.shutil, "which", lambda name: "/usr/bin/" + name if name == "notify-send" else None) 
    assert n._command("Title", "Body") == ["notify-send", "Title", "Body"] 
 
 
def test_command_is_none_when_no_notifier_is_installed(monkeypatch): 
    monkeypatch.setattr(n.sys, "platform", "linux") 
    monkeypatch.setattr(n.shutil, "which", lambda name: None) 
    assert n._command("Title", "Body") is None 
 
 
def test_command_uses_osascript_on_macos(monkeypatch): 
    monkeypatch.setattr(n.sys, "platform", "darwin") 
    monkeypatch.setattr(n.shutil, "which", lambda name: "/usr/bin/osascript" if name == "osascript" else None) 
    cmd = n._command("Title", "say \"hi\"") 
    assert cmd[0] == "osascript" and cmd[1] == "-e" 
    assert cmd[2] == "display notification \"say \\\"hi\\\"\" with title \"Title\"" 
 
 
def test_command_uses_powershell_on_windows(monkeypatch): 
    monkeypatch.setattr(n.sys, "platform", "win32") 
    monkeypatch.setattr(n.shutil, "which", lambda name: "powershell" if name == "powershell" else None) 
    cmd = n._command("Title", "Body") 
    assert cmd[0] == "powershell" and "ShowBalloonTip" in cmd[-1] 
 
 
def test_notify_passes_the_text_in_environment_variables_on_windows(monkeypatch): 
    monkeypatch.setattr(n.sys, "platform", "win32") 
    monkeypatch.setattr(n.shutil, "which", lambda name: "powershell") 
    seen = {} 
 
    def fake_run(cmd, **kw): 
        seen["cmd"] = cmd 
        seen["env"] = kw.get("env") 
 
    assert n.notify("Brewery: run completed", "step 10/10", runner=fake_run) is True 
    assert seen["env"]["BREWERY_NOTIFY_TITLE"] == "Brewery: run completed" 
    assert seen["env"]["BREWERY_NOTIFY_BODY"] == "step 10/10" 
 
 
def test_notify_is_false_without_a_notifier(monkeypatch): 
    monkeypatch.setattr(n.sys, "platform", "linux") 
    monkeypatch.setattr(n.shutil, "which", lambda name: None) 
    assert n.notify("t", "b", runner=lambda *a, **k: None) is False 
 
 
def test_notify_never_raises(monkeypatch): 
    monkeypatch.setattr(n.sys, "platform", "linux") 
    monkeypatch.setattr(n.shutil, "which", lambda name: "notify-send") 
 
    def boom(*a, **k): 
        raise OSError("nope") 
 
    assert n.notify("t", "b", runner=boom) is False 
