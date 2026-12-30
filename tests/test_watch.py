"""brewery watch: sparkline, bar, duration formatting, render and the follow loop.""" 
 

import json
import os
from pathlib import Path

from brewery_ai.ui import watch as w  # type: ignore[attr-defined]


def test_sparkline_scales_between_min_and_max(): 
    line = w.sparkline([1.0, 2.0, 3.0]) 
    assert len(line) == 3  
    assert line[0] == w.SPARK_CHARS[0] and line[-1] == w.SPARK_CHARS[-1] 
    assert w.sparkline([]) == "" 
    assert w.sparkline([2.0, 2.0]) == w.SPARK_CHARS[0] * 2  
    assert len(w.sparkline(list(range(100)), width=10)) == 10  
 
 
def test_bar_and_duration_formatting(): 
    assert w.bar(0.5, width=10) == "[#####-----]" 
    assert w.bar(2.0, width=4) == "[####]" 
    assert w.bar(-1.0, width=4) == "[----]" 
    assert w.fmt_duration(45) == "45s" 
    assert w.fmt_duration(185) == "3m05s" 
    assert w.fmt_duration(7200) == "2h00m" 
    assert w.fmt_duration(None) == "-" 
 
 
def _write_run(run_dir: Path, state: str, rows: list[dict], **extra): 
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "status.json").write_text(json.dumps({"state": state, "pid": os.getpid(), **extra}), encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + chr(10) for r in rows), encoding="utf-8") 
 
 
def test_render_shows_progress_loss_and_throughput(tmp_path): 
    rows = [{"step": 1, "loss": 3.0}, {"step": 2, "loss": 1.0}] 
    _write_run(tmp_path / "run1", "training", rows, step=2, max_steps=10, epoch=0.2, tokens_per_s=1234.0, eta_s=80.0, elapsed_s=20.0, vram_gb=5.5) 
    text = w.render(tmp_path / "run1") 
    assert "run1: training" in text 
    assert "20.0%" in text and "step 2/10" in text 
    assert "loss 1.0000" in text and "best 1.0000" in text 
    assert "1234 tok/s" in text and "ETA 1m20s" in text and "VRAM 5.5 GB" in text 
 
 
def test_render_handles_a_missing_run(tmp_path): 
    assert "unknown" in w.render(tmp_path / "nope") 
 
 
def test_render_shows_the_error(tmp_path): 
    _write_run(tmp_path / "bad", "failed", [], error="CUDA out of memory") 
    assert "error: CUDA out of memory" in w.render(tmp_path / "bad") 
 
 
def test_watch_without_follow_prints_once(tmp_path): 
    _write_run(tmp_path / "r", "training", [], step=1, max_steps=4) 
    lines = [] 
    assert w.watch(tmp_path / "r", out=lines.append) == 0  
    assert len(lines) == 1  
 
 
def test_watch_follow_polls_until_the_run_completes(tmp_path): 
    run_dir = tmp_path / "r" 
    _write_run(run_dir, "training", [], step=1, max_steps=4) 
    calls = [] 
 
    def fake_sleep(seconds): 
        calls.append(seconds) 
        if len(calls) == 2: 
            _write_run(run_dir, "completed", [], step=4, max_steps=4) 
 
    lines = [] 
    code = w.watch(run_dir, follow=True, interval=0.5, sleep=fake_sleep, out=lines.append, max_polls=10) 
    assert code == 0  
    assert len(lines) == 3 and len(calls) == 2  
    assert "completed" in lines[-1] 
 
 
def test_watch_returns_one_for_a_failed_run(tmp_path): 
    _write_run(tmp_path / "r", "failed", [], error="boom") 
    assert w.watch(tmp_path / "r", out=lambda s: None) == 1  
 
 
def test_watch_follow_notifies_when_the_run_ends(tmp_path, monkeypatch): 
    import brewery_ai.ui.notify as notify_mod
 
    run_dir = tmp_path / "r" 
    _write_run(run_dir, "completed", [], step=4, max_steps=4, message="done") 
    sent = [] 
    monkeypatch.setattr(notify_mod, "notify", lambda title, body: sent.append((title, body))) 
    assert w.watch(run_dir, follow=True, notify=True, sleep=lambda s: None, out=lambda s: None) == 0  
    assert sent and "completed" in sent[0][0] 
 
 
def test_watch_cli_is_registered(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["watch", "run_dir", "--follow", "--notify"]) 
    assert args.cmd == "watch" and args.follow and args.notify and args.run_dir == "run_dir" 
