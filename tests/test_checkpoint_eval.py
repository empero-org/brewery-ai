"""Eval-driven best checkpoint and early stopping: TrainingArguments wiring and callbacks.""" 
 
from types import SimpleNamespace

from brewery_ai.models.registry import get_model
from brewery_ai.train.config import RuntimeSettings, build_job
from brewery_ai.train.runner import training_arguments, training_callbacks


def _job(tmp_path, **overrides): 
    m = get_model("Qwen/Qwen3-0.6B") 
    job, report = build_job(model=m, project="t", method="lora", objective="sft", train_path=str(tmp_path / "d.jsonl"), eval_path=None, num_train=100, vram_gb=12, bf16=True, overrides=overrides) 
    assert not report["errors"], report 
    return job 
 
 
def test_runtime_settings_defaults(): 
    s = RuntimeSettings() 
    assert s.best_checkpoint is False and s.early_stop_patience == 0  
 
 
def test_build_job_passes_the_flags_through(tmp_path): 
    job = _job(tmp_path, best_checkpoint=True, early_stop_patience=3) 
    assert job.runtime.best_checkpoint is True and job.runtime.early_stop_patience == 3  
 
 
def test_best_checkpoint_loads_the_best_model_at_the_end(tmp_path): 

    job = _job(tmp_path, best_checkpoint=True)
    job.runtime.eval_steps = 7
    job.runtime.save_steps = 25
    kw = training_arguments(job, tmp_path, "bf16", 100, True) 
    assert kw.load_best_model_at_end is True 
    assert kw.metric_for_best_model == "eval_loss" 
    assert kw.greater_is_better is False 
    assert kw.save_steps % kw.eval_steps == 0 and kw.save_steps >= kw.eval_steps 
 
 
def test_best_checkpoint_is_off_by_default(tmp_path): 
    job = _job(tmp_path) 
    kw = training_arguments(job, tmp_path, "bf16", 100, True) 
    assert kw.load_best_model_at_end is False 
 
 
def test_best_checkpoint_needs_eval_data(tmp_path): 
    job = _job(tmp_path, best_checkpoint=True) 
    kw = training_arguments(job, tmp_path, "bf16", 100, False) 
    assert kw.load_best_model_at_end is False 
 
 
def _stub_job(patience=0): 
    return SimpleNamespace(optim=SimpleNamespace(micro_batch_size=2, grad_accum=2), data=SimpleNamespace(max_seq_len=128), runtime=SimpleNamespace(num_gpus=1, early_stop_patience=patience)) 
 
 
def _status(): 
    return SimpleNamespace(set=lambda **kw: None, log_metrics=lambda r: None) 
 
 
def test_early_stopping_callback_is_added_with_patience_and_eval(): 
    cbs = training_callbacks(_stub_job(2), _status(), 100, has_eval=True) 
    names = [type(c).__name__ for c in cbs] 
    assert "EarlyStoppingCallback" in names 
    assert cbs[names.index("EarlyStoppingCallback")].early_stopping_patience == 2  
 
 
def test_early_stopping_callback_needs_eval_and_patience(): 
    assert "EarlyStoppingCallback" not in [type(c).__name__ for c in training_callbacks(_stub_job(0), _status(), 100, has_eval=True)] 
    assert "EarlyStoppingCallback" not in [type(c).__name__ for c in training_callbacks(_stub_job(2), _status(), 100, has_eval=False)] 
 
 
def test_cli_train_accepts_best_checkpoint_and_early_stop(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["train", "job.yaml", "--best-checkpoint", "--early-stop", "4"]) 
    assert args.best_checkpoint is True and args.early_stop == 4  
