"""Live training metrics: metrics.jsonl rows, derived throughput/progress and the callback.""" 
 
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from brewery_ai.train import metrics  # type: ignore[attr-defined]
from brewery_ai.train.status import StatusWriter


def test_read_metrics_skips_a_broken_last_line(tmp_path): 
    path = tmp_path / metrics.METRICS_FILE 
    path.write_text("{\"step\": 1, \"loss\": 2.0}" + chr(10) + "{\"step\": 2, \"loss\": 1." + chr(10), encoding="utf-8") 
    rows = metrics.read_metrics(tmp_path) 
    assert rows == [{"step": 1, "loss": 2.0}] 
 
 
def test_read_metrics_handles_a_missing_file(tmp_path): 
    assert metrics.read_metrics(tmp_path) == [] 
 
 
def test_loss_curve_keeps_finite_numbers_only(): 
    rows = [{"step": 1, "loss": 2.0}, {"step": 2, "loss": float("nan")}, {"step": 3, "loss": "oops"}, {"step": 4, "eval_loss": 1.5}] 
    assert metrics.loss_curve(rows) == [(1, 2.0)] 
    assert metrics.loss_curve(rows, key="eval_loss") == [(4, 1.5)] 
 
 
def test_tokens_per_second(): 
    assert metrics.tokens_per_second(1000, 2.0) == 500.0  
    assert metrics.tokens_per_second(0, 2.0) is None 
    assert metrics.tokens_per_second(1000, 0) is None


def test_truncate_metrics_after_drops_rows_past_the_checkpoint(tmp_path):
    path = tmp_path / metrics.METRICS_FILE
    path.write_text("".join(json.dumps({"step": s, "loss": 1.0}) + chr(10) for s in (1, 2, 3, 4)), encoding="utf-8")
    metrics._truncate_metrics_after(SimpleNamespace(run_dir=tmp_path), 2)
    assert [r["step"] for r in metrics.read_metrics(tmp_path)] == [1, 2] 
 
 
def test_progress_and_eta(): 
    assert metrics.progress(5, 10, 50.0) == {"fraction": 0.5, "eta_s": 50.0} 
    assert metrics.progress(0, 10, 0.0) == {"fraction": 0.0, "eta_s": 0.0} 
    assert metrics.progress(5, 0, 50.0) == {"fraction": 0.0, "eta_s": 0.0} 
    assert metrics.progress(20, 10, 50.0)["fraction"] == 1.0  
 
 
def test_build_record_keeps_the_trainer_numbers_and_derives_throughput(monkeypatch): 
    monkeypatch.setattr(metrics, "peak_vram_gb", lambda: 4.5) 
    logs = {"loss": 1.23456789, "learning_rate": 2e-4, "grad_norm": 0.5, "eval_loss": None, "bad": float("nan")} 
    record = metrics.build_record(10, 100, 0.25, logs, elapsed_s=20.0, steps_done=5, tokens_per_step=4000) 
    assert record["step"] == 10 and record["max_steps"] == 100 and record["epoch"] == 0.25  
    assert record["loss"] == pytest.approx(1.234568) 
    assert record["learning_rate"] == 2e-4 and record["grad_norm"] == 0.5  
    assert "eval_loss" not in record and "bad" not in record 
    assert record["tokens_per_s"] == 1000.0  
    assert record["vram_gb"] == 4.5  
    assert record["fraction"] == 0.1 and record["eta_s"] == pytest.approx(180.0) 
 
 
def test_metrics_callback_writes_rows_and_updates_status(tmp_path): 
    status = StatusWriter(tmp_path) 
    callback = metrics.make_metrics_callback(status, tokens_per_step=2000, max_steps_hint=20) 
    state = SimpleNamespace(global_step=0, max_steps=20, epoch=0.0) 
    callback.on_train_begin(None, state, None) 
    state.global_step = 2  
    state.epoch = 0.1  
    callback.on_log(None, state, SimpleNamespace(), logs={"loss": 1.5, "learning_rate": 1e-4, "grad_norm": 0.3}) 
    rows = metrics.read_metrics(tmp_path) 
    assert len(rows) == 1  
    assert rows[0]["step"] == 2 and rows[0]["loss"] == 1.5  
    assert "tokens_per_s" in rows[0] 
    data = json.loads((tmp_path / "status.json").read_text(encoding="utf-8")) 
    assert data["step"] == 2 and data["loss"] == 1.5  
    assert data["loss_history"] == [[2, 1.5]] 
    assert data["max_steps"] == 20  
 
 
def test_training_callbacks_includes_status_and_metrics(): 
    from brewery_ai.train import runner
 
    job = SimpleNamespace(optim=SimpleNamespace(micro_batch_size=2, grad_accum=4), data=SimpleNamespace(max_seq_len=512), runtime=SimpleNamespace(num_gpus=1)) 
    status = SimpleNamespace(set=lambda **kw: None, log_metrics=lambda r: None, run_dir=Path(".")) 
    cbs = runner.training_callbacks(job, status, 100) 
    assert len(cbs) == 2  
    assert cbs[1].__class__.__name__ == "MetricsCallback" 


def test_metrics_callback_skips_the_train_end_repeat(tmp_path):
    status = StatusWriter(tmp_path)
    callback = metrics.make_metrics_callback(status, tokens_per_step=2000, max_steps_hint=20)
    state = SimpleNamespace(global_step=0, max_steps=20, epoch=0.0)
    callback.on_train_begin(None, state, None)
    state.global_step = 2
    callback.on_log(None, state, SimpleNamespace(), logs={"loss": 1.5, "learning_rate": 1e-4})
    # transformers' train-end log event repeats the last step with no loss
    callback.on_log(None, state, SimpleNamespace(), logs={"train_runtime": 1.2, "train_loss": 1.5})
    rows = metrics.read_metrics(tmp_path)
    assert [r["step"] for r in rows] == [2]


def test_metrics_callback_after_resume_does_not_repeat_the_checkpoint_step(tmp_path):
    path = tmp_path / metrics.METRICS_FILE
    path.write_text("".join(json.dumps({"step": s, "loss": 1.0}) + chr(10) for s in (1, 2, 3)), encoding="utf-8")
    status = StatusWriter(tmp_path)
    callback = metrics.make_metrics_callback(status, tokens_per_step=2000, max_steps_hint=6)
    state = SimpleNamespace(global_step=3, max_steps=6, epoch=0.5)
    callback.on_train_begin(None, state, None)
    state.global_step = 4
    callback.on_log(None, state, SimpleNamespace(), logs={"loss": 0.9})
    state.global_step = 6
    callback.on_log(None, state, SimpleNamespace(), logs={"loss": 0.8})
    callback.on_log(None, state, SimpleNamespace(), logs={"train_loss": 0.8})
    rows = metrics.read_metrics(tmp_path)
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 6]
