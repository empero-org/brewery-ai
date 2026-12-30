"""brewery watch: a small live dashboard for a training run.
loss sparkline, throughput and ETA. With --follow it polls until the run reaches a 
terminal state; --notify raises a desktop notification when a followed run ends. 
""" 
 
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

SPARK_CHARS = "".join(chr(c) for c in (0x2581, 0x2582, 0x2583, 0x2584, 0x2585, 0x2586, 0x2587, 0x2588)) 
TERMINAL_STATES = ("completed", "stopped", "failed", "cancelled", "crashed", "stale")  # stale = read_status saw a dead worker
 
 
def sparkline(values: list[float], width: int = 48) -> str: 
    """One-line unicode sparkline of the last ``width`` values, scaled between min and max.""" 
    vals = [float(v) for v in values if v is not None][-width:] 
    if not vals: 
        return "" 
    lo, hi = min(vals), max(vals) 
    if hi - lo <= 1e-12: 
        return SPARK_CHARS[0] * len(vals) 
    top = len(SPARK_CHARS) - 1  
    return "".join(SPARK_CHARS[max(0, min(top, int(round((v - lo) / (hi - lo) * top))))] for v in vals) 
 
 
def bar(fraction: float, width: int = 30) -> str: 
    """[####------] progress bar for a 0..1 fraction.""" 
    frac = min(max(float(fraction or 0.0), 0.0), 1.0) 
    filled = int(round(frac * width)) 
    return "[" + "#" * filled + "-" * (width - filled) + "]" 
 
 
def fmt_duration(seconds: float | None) -> str: 
    """Human duration: 45s, 3m05s, 2h10m.""" 
    if seconds is None or seconds != seconds:  # None or NaN 
        return "-" 
    seconds = max(0, int(round(seconds))) 
    hours, rem = divmod(seconds, 3600) 
    minutes, secs = divmod(rem, 60) 
    if hours: 
        return f"{hours}h{minutes:02d}m" 
    if minutes: 
        return f"{minutes}m{secs:02d}s" 
    return f"{secs}s" 
 
 
def render(run_dir: str | Path) -> str: 
    """Multi-line snapshot of a run; tolerant of missing files and half-written JSON.""" 
    from brewery_ai.train import metrics
    from brewery_ai.train.status import read_status
 
    status = read_status(run_dir) or {} 
    curve = metrics.loss_curve(metrics.read_metrics(run_dir)) 
    state = status.get("state", "unknown") 
    step = status.get("step") or 0  
    max_steps = status.get("max_steps") or 0  
    frac = status.get("fraction") 
    if frac is None: 
        frac = (step / max_steps) if max_steps else 0.0  
    lines = [f"run {Path(run_dir).name}: {state}"] 
    lines.append(f"  {bar(frac)} {frac * 100:5.1f}%  step {step}/{max_steps or '?'}  epoch {status.get('epoch', 0)}") 
    if curve: 
        values = [v for _, v in curve] 
        lines.append(f"  loss {values[-1]:.4f}  (best {min(values):.4f})  {sparkline(values)}") 
    elif status.get("loss") is not None: 
        lines.append(f"  loss {float(status['loss']):.4f}") 
    bits = [] 
    if status.get("tokens_per_s"): 
        bits.append(f"{float(status['tokens_per_s']):.0f} tok/s") 
    vram = status.get("vram_gb", status.get("gpu_mem_gb")) 
    if vram: 
        bits.append(f"VRAM {vram} GB") 
    if status.get("elapsed_s"): 
        bits.append(f"elapsed {fmt_duration(status['elapsed_s'])}") 
    if state == "training" and status.get("eta_s") is not None: 
        bits.append(f"ETA {fmt_duration(status['eta_s'])}") 
    if bits: 
        lines.append("  " + "  ".join(bits)) 
    if status.get("error"): 
        lines.append(f"  error: {str(status['error'])[:200]}") 
    return chr(10).join(lines) 
 
 
def _notify_end(run_dir: Path, state: str, status: dict[str, Any]) -> None:
    """Desktop notification that a followed run ended (never raises).""" 
    try: 
        from brewery_ai.ui.notify import notify
 
        detail = status.get("message") or status.get("error") or f"step {status.get('step', 0)}/{status.get('max_steps', 0)}" 
        notify(f"Brewery: {run_dir.name} {state}", str(detail)[:200]) 
    except Exception: 
        pass 
 
 
def watch( 
    run_dir: str | Path, 
    *, 
    follow: bool = False, 
    interval: float = 2.0, 
    notify: bool = False, 
    sleep: Callable[[float], None] = time.sleep, 
    out: Callable[[str], Any] | None = None, 
    max_polls: int | None = None, 
) -> int: 
    """Print the dashboard once, or poll it until the run ends. Returns 0 unless the run failed.""" 
    from brewery_ai.train.status import read_status
 
    run_dir = Path(run_dir) 
    emit = out or (lambda line: print(line, flush=True))  # flush so --follow shows progress when redirected
    polls = 0  
    while True: 
        emit(render(run_dir)) 
        status = read_status(run_dir) or {} 
        state = status.get("state") 
        if not follow or state in TERMINAL_STATES: 
            if notify and state in TERMINAL_STATES: 
                _notify_end(run_dir, str(state), status) 
            return 1 if state in ("failed", "crashed", "stale") else 0  
        polls += 1  
        if max_polls is not None and polls >= max_polls: 
            return 0  
        sleep(max(0.05, float(interval))) 
