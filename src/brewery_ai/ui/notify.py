"""Desktop notifications: tell the user a long run ended, on every OS.
PowerShell, macOS osascript, Linux notify-send) and quietly does nothing when none is 
available. brewery watch --notify and the job manager use it; it never raises. 
""" 
 
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from typing import Any

log = logging.getLogger("brewery.notify") 
 
WINDOWS_SCRIPT = ( 
    "Add-Type -AssemblyName System.Windows.Forms; " 
    "$n = New-Object System.Windows.Forms.NotifyIcon; " 
    "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; " 
    "$n.ShowBalloonTip(5000, $env:BREWERY_NOTIFY_TITLE, $env:BREWERY_NOTIFY_BODY, 'Info'); " 
    "Start-Sleep -Seconds 1; $n.Dispose()" 
) 
 
 
def _applescript(text: str) -> str: 
    return str(text).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34)) 
 
 
def _command(title: str, body: str) -> list[str] | None: 
    """The command line that shows a notification on this platform (None when there is none).""" 
    if sys.platform == "darwin": 
        if not shutil.which("osascript"): 
            return None 
        script = "display notification " + chr(34) + _applescript(body) + chr(34) + " with title " + chr(34) + _applescript(title) + chr(34) 
        return ["osascript", "-e", script] 
    if sys.platform.startswith("win"): 
        if not shutil.which("powershell"): 
            return None 
        return ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", WINDOWS_SCRIPT] 
    if shutil.which("notify-send"): 
        return ["notify-send", title, body] 
    return None 
 
 
def notify(title: str, body: str = "", *, timeout: float = 10.0, runner: Callable[..., Any] | None = None) -> bool: 
    """Show a desktop notification. Returns True when a notifier was launched (never raises).""" 
    try: 
        cmd = _command(title, body) 
        if cmd is None: 
            log.debug("no desktop notifier available") 
            return False 
        env = None 
        if sys.platform.startswith("win"): 
            env = {**os.environ, "BREWERY_NOTIFY_TITLE": title[:120], "BREWERY_NOTIFY_BODY": body[:200]} 
        run = runner or subprocess.run 
        run(cmd, check=False, timeout=timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env) 
        return True 
    except Exception as exc:  # noqa: BLE001 - a notification must never break a run 
        log.debug("notification failed: %s", exc) 
        return False 
