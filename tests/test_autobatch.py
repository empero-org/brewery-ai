"""Auto batch-size probe: picks the largest batch that fits and keeps the effective batch.""" 
 
import pytest

from brewery_ai.train import autobatch


def test_is_oom_recognises_memory_errors(): 
    assert autobatch.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")) 
    assert autobatch.is_oom(RuntimeError("HIP out of memory")) 
    assert not autobatch.is_oom(ValueError("shape mismatch")) 
 
 
def test_probe_doubles_until_it_does_not_fit(): 
    seen = [] 
 
    def step(size): 
        seen.append(size) 
        if size > 4: 
            raise RuntimeError("CUDA out of memory") 
 
    assert autobatch.probe_batch_size(step, 1, max_batch=64) == 4  
    assert seen == [1, 2, 4, 8] 
 
 
def test_probe_halves_when_the_configured_batch_is_too_big(): 
    def step(size): 
        if size > 2: 
            raise RuntimeError("CUDA out of memory") 
 
    assert autobatch.probe_batch_size(step, 8, max_batch=64) == 2  
 
 
def test_probe_returns_none_when_even_one_does_not_fit(): 
    def step(size): 
        raise RuntimeError("CUDA out of memory") 
 
    assert autobatch.probe_batch_size(step, 4) is None 
 
 
def test_probe_reraises_other_errors(): 
    def step(size): 
        raise ValueError("shape mismatch") 
 
    with pytest.raises(ValueError): 
        autobatch.probe_batch_size(step, 2) 
 
 
def test_probe_stops_at_max_batch(): 
    assert autobatch.probe_batch_size(lambda n: None, 4, max_batch=16) == 16  
 
 
def test_grad_accum_for_keeps_the_effective_batch(): 
    assert autobatch.grad_accum_for(32, 8) == 4  
    assert autobatch.grad_accum_for(32, 32) == 1  
    assert autobatch.grad_accum_for(32, 64) == 1  
    assert autobatch.grad_accum_for(30, 8) == 4  
 
 
def test_auto_batch_size_is_none_without_cuda(monkeypatch): 
    import torch
 
    if torch.cuda.is_available(): 
        pytest.skip("needs a machine without CUDA") 
    monkeypatch.setattr(autobatch, "probe_batch_size", lambda *a, **k: pytest.fail("must not probe")) 
    assert autobatch.auto_batch_size(object(), None, [1, 2], 4) is None 
 
 
def test_apply_auto_batch_updates_the_training_arguments(monkeypatch): 
    from types import SimpleNamespace

    from brewery_ai.train import runner
 
    class Status: 
        def __init__(self): 
            self.updates = [] 
 
        def set(self, **kw): 
            self.updates.append(kw) 
 
    job = SimpleNamespace(runtime=SimpleNamespace(auto_batch_size=True), optim=SimpleNamespace(micro_batch_size=2, grad_accum=8)) 
    args = SimpleNamespace(per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=8) 
    monkeypatch.setattr(autobatch, "auto_batch_size", lambda model, collator, items, start, **kw: 8) 
    status = Status() 
    runner.apply_auto_batch(job, args, object(), None, [1, 2, 3], status) 
    assert args.per_device_train_batch_size == 8 and args.per_device_eval_batch_size == 8  
    assert args.gradient_accumulation_steps == 2  
    assert any("auto batch size: 8" in u.get("message", "") for u in status.updates) 
 
 
def test_apply_auto_batch_does_nothing_when_not_requested(): 
    from types import SimpleNamespace

    from brewery_ai.train import runner
 
    job = SimpleNamespace(runtime=SimpleNamespace(auto_batch_size=False), optim=SimpleNamespace(micro_batch_size=2, grad_accum=8)) 
    args = SimpleNamespace(per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=8) 
    runner.apply_auto_batch(job, args, object(), None, [1], SimpleNamespace(set=lambda **kw: None)) 
    assert args.per_device_train_batch_size == 2 and args.gradient_accumulation_steps == 8  
 
 
def test_runtime_settings_accept_auto_batch_size(): 
    from brewery_ai.train.config import RuntimeSettings
 
    assert RuntimeSettings().auto_batch_size is False 
    assert RuntimeSettings(auto_batch_size=True).auto_batch_size is True 
 
 
def test_cli_train_accepts_auto_batch_flag(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["train", "job.yaml", "--auto-batch"]) 
    assert args.auto_batch is True


def test_probe_stops_when_a_batch_exceeds_the_vram_budget():
    from brewery_ai.train.autobatch import OverMemoryBudget, is_oom, probe_batch_size

    seen = []

    def step(n):
        seen.append(n)
        if n >= 8:
            raise OverMemoryBudget(n, 15.9, 10.8)

    assert probe_batch_size(step, 4) == 4
    assert seen == [4, 8]
    assert is_oom(OverMemoryBudget(8, 15.9, 10.8))


def test_apply_auto_batch_updates_the_job_and_the_metrics_callback(monkeypatch):
    from types import SimpleNamespace

    from brewery_ai.train import runner

    job = SimpleNamespace(runtime=SimpleNamespace(auto_batch_size=True, num_gpus=1), optim=SimpleNamespace(micro_batch_size=2, grad_accum=8), data=SimpleNamespace(max_seq_len=512))
    args = SimpleNamespace(per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=8)
    cb = SimpleNamespace(tokens_per_step=2 * 8 * 512)
    monkeypatch.setattr(autobatch, "auto_batch_size", lambda model, collator, items, start, **kw: 8)
    runner.apply_auto_batch(job, args, object(), None, [1, 2, 3], SimpleNamespace(set=lambda **kw: None), [cb])
    assert job.optim.micro_batch_size == 8 and job.optim.grad_accum == 2
    assert cb.tokens_per_step == 8 * 2 * 512


def test_apply_auto_batch_never_raises_the_effective_batch(monkeypatch):  
    from types import SimpleNamespace

    from brewery_ai.train import runner
  
    job = SimpleNamespace(runtime=SimpleNamespace(auto_batch_size=True, num_gpus=1), optim=SimpleNamespace(micro_batch_size=2, grad_accum=4), data=SimpleNamespace(max_seq_len=256))  
    args = SimpleNamespace(per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=4)  
    seen = {}  
  
    def probe(model, collator, items, start, **kw):  
        seen.update(kw)  
        return 64  # a probe that ignores its cap must not be able to change the effective batch  
  
    monkeypatch.setattr(autobatch, "auto_batch_size", probe)  
    msgs = []  
    runner.apply_auto_batch(job, args, object(), None, [1, 2, 3], SimpleNamespace(set=lambda **kw: msgs.append(kw.get("message"))))  
    assert seen["max_batch"] == 8  # effective batch = 2 x 4  
    assert args.per_device_train_batch_size == 8  
    assert args.per_device_train_batch_size * args.gradient_accumulation_steps == 8  
    assert any("effective batch at 8" in m for m in msgs)  


def test_apply_auto_batch_returns_the_change_for_results(monkeypatch):
    from types import SimpleNamespace

    from brewery_ai.train import runner

    job = SimpleNamespace(runtime=SimpleNamespace(auto_batch_size=True, num_gpus=1), optim=SimpleNamespace(micro_batch_size=2, grad_accum=8), data=SimpleNamespace(max_seq_len=512))
    args = SimpleNamespace(per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=8)
    monkeypatch.setattr(autobatch, "auto_batch_size", lambda model, collator, items, start, **kw: 8)
    change = runner.apply_auto_batch(job, args, object(), None, [1, 2, 3], SimpleNamespace(set=lambda **kw: None))
    assert change == {"configured_micro_batch": 2, "micro_batch_size": 8, "grad_accum": 2, "effective_batch": 16}
