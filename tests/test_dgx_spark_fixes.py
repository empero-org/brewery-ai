# Regression tests for the DGX Spark (GB10, sm_121, unified memory) findings, 2026-12-16.  
  
from types import SimpleNamespace

from brewery_ai.etf.io import drop_report
from brewery_ai.hardware import estimate as est
from brewery_ai.hardware.kernels import arch_supported
from brewery_ai.hardware.probe import _mem_gb, nvidia_gpus


def test_probe_keeps_a_unified_memory_gpu_whose_size_nvidia_smi_reports_as_na(monkeypatch):  
    from brewery_ai.hardware import probe
  
    row = '0, NVIDIA GB10, [N/A], [N/A], 580.196.07, 12.1'  
    monkeypatch.setattr(probe, '_nvidia_smi', lambda: 'nvidia-smi')  
    monkeypatch.setattr(probe, '_run', lambda cmd: row if '--query-gpu' in ' '.join(cmd) else 'CUDA Version: 13.0')  
    monkeypatch.setattr(probe, '_torch_total_gb', lambda: 121.6)  
    gpus, cuda = nvidia_gpus()  
    assert len(gpus) == 1  
    assert gpus[0]['name'] == 'NVIDIA GB10'  
    assert gpus[0]['vram_gb'] == 121.6  
    assert gpus[0]['unified_memory'] is True  
    assert gpus[0]['compute_capability'] == '12.1'  
    assert cuda == '13.0'  
  
  
def test_probe_memory_parser_rejects_na_and_reads_numbers():  
    assert _mem_gb('[N/A]') is None  
    assert _mem_gb(' 16384') == 16.0  
  
  
def test_sm120_kernels_count_as_supported_on_sm121():  
    assert arch_supported('12.1', ['sm_120']) is True  
    assert arch_supported('8.6', ['sm_80']) is True  
    assert arch_supported('12.1', ['sm_90']) is False  
    assert arch_supported('12.1', ['compute_90']) is True  # older PTX can still JIT  
  
  
def test_job_shape_uses_the_jobs_own_micro_batch_and_checkpointing():  
    job = SimpleNamespace(  
        method='lora', objective='sft',  
        data=SimpleNamespace(max_seq_len=2048), lora=SimpleNamespace(rank=16),  
        optim=SimpleNamespace(micro_batch_size=8, optimizer='adamw_torch_fused'),  
        runtime=SimpleNamespace(gradient_checkpointing=False, precision='bf16', packing=False),  
        grpo=None, image=None,  
    )  
    shape = est.job_shape(job)  
    assert shape.micro_batch == 8  
    assert shape.gradient_checkpointing is False  
    assert shape.seq_len == 2048  
  
  
def test_tokens_per_sample_reads_short_chat_rows(tmp_path):  
    import json
  
    path = tmp_path / 'sft.jsonl'  
    rows = [{'messages': [{'role': 'user', 'content': 'hi ' * 20}, {'role': 'assistant', 'content': 'ok ' * 20}]} for _ in range(5)]  
    path.write_text(chr(10).join(json.dumps(r) for r in rows), encoding='utf-8')  
    tokens = est.estimate_tokens_per_sample(path, 1024)  
    assert tokens is not None and 16 <= tokens < 200  
  
  
def test_tokens_per_sample_is_none_for_a_missing_file(tmp_path):  
    assert est.estimate_tokens_per_sample(tmp_path / 'nope.jsonl', 1024) is None  
  
  
def test_drop_report_counts_invalid_rows_by_reason(tmp_path):  
    import json
  
    path = tmp_path / 'bad.jsonl'  
    rows = [  
        json.dumps({'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}),  
        json.dumps({'prompt': 'q', 'chosen': 'a', 'rejected': 'b'}),  
        'not json',  
    ]  
    path.write_text(chr(10).join(rows), encoding='utf-8')  
    report = drop_report(path)  
    assert sum(report.values()) == 2  
    assert report.get('invalid JSON') == 1  
  
  
def test_cli_has_a_stop_command():  
    from brewery_ai.cli import _parser
  
    assert _parser().parse_args(['stop']).cmd == 'stop'  
    assert _parser().parse_args(['stop', 'job-1']).job == 'job-1'  
  
  
def test_compile_override_is_accepted_by_build_job():  
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job
  
    m = get_model('Qwen/Qwen3-8B')  
    job, report = build_job(model=m, project='t', method='lora', objective='sft', train_path='data/train.jsonl', eval_path=None, num_train=100, vram_gb=80.0, overrides={'compile': True})  
    assert not report['errors'], report['errors']  
    assert job.runtime.compile is True  
  
  
def test_gguf_quantize_discovery_finds_a_named_build_directory(tmp_path):  
    from brewery_ai.train.export import _quantize_candidates
  
    built = tmp_path / 'build-dgx' / 'bin'  
    built.mkdir(parents=True)  
    exe = built / ('llama-quantize.exe' if __import__('os').name == 'nt' else 'llama-quantize')  
    exe.write_text('x', encoding='utf-8')  
    assert exe in _quantize_candidates(tmp_path)


def test_training_arguments_asks_the_trainer_to_count_real_tokens(tmp_path):
    import dataclasses

    import pytest
    pytest.importorskip('transformers')
    from transformers import TrainingArguments

    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job
    from brewery_ai.train.runner import training_arguments
    if 'include_num_input_tokens_seen' not in {f.name for f in dataclasses.fields(TrainingArguments)}:
        pytest.skip('this transformers has no token counter')
    job, report = build_job(model=get_model('Qwen/Qwen3-8B'), project='t', method='lora', objective='sft', train_path='data/train.jsonl', eval_path=None, num_train=100, vram_gb=80.0)
    args = training_arguments(job, tmp_path, 'bf16', 100, False)
    assert args.include_num_input_tokens_seen in ('non_padding', True)


def test_metrics_callback_reports_real_tokens_from_the_trainer_counter():
    from brewery_ai.train.metrics import make_metrics_callback
    rows = []
    status = SimpleNamespace(log_metrics=lambda r: rows.append(r), set=lambda **k: None)
    cb = make_metrics_callback(status, tokens_per_step=16384, max_steps_hint=10)
    state = SimpleNamespace(global_step=0, max_steps=10, epoch=0.0, num_input_tokens_seen=0)
    cb.on_train_begin(None, state, None)
    state.global_step = 1
    state.num_input_tokens_seen = 1712
    cb.on_log(None, state, None, logs={'loss': 1.0})
    state.global_step = 2
    state.num_input_tokens_seen = 3424
    cb.on_log(None, state, None, logs={'loss': 1.0})
    last = rows[-1]
    assert 'tokens_per_s_nominal' in last
    assert last['tokens_per_s_nominal'] > last['tokens_per_s'] * 5
    # a log event that closes the run repeats the last step: the real figure stays
    cb.on_log(None, state, None, logs={'train_runtime': 1.0})
    assert rows[-1]['tokens_per_s_nominal'] > rows[-1]['tokens_per_s'] * 5


def test_stop_without_argument_finds_a_training_job(tmp_path, monkeypatch):
    import brewery_ai.cli as cli
    import brewery_ai.jobs.manager as manager
    import brewery_ai.paths as paths
    from brewery_ai.project import Project
    calls = []

    class FakeJM:
        def __init__(self, project):
            pass

        def status(self, job_id, log_lines=0):
            return {'state': 'training' if job_id == 'b' else 'completed'}

        def stop(self, job_id):
            calls.append(job_id)
            return 'stop requested'

    monkeypatch.setattr(manager, 'JobManager', FakeJM)
    fake = SimpleNamespace(state=SimpleNamespace(jobs=[{'job_id': 'a'}, {'job_id': 'b'}]))
    monkeypatch.setattr(Project, 'load', classmethod(lambda cls, root: fake))
    monkeypatch.setattr(paths, 'find_project_root', lambda *a, **k: tmp_path)
    rc = cli._stop(SimpleNamespace(project=None, job=None))
    assert rc == 0 and calls == ['b']


def test_record_calibration_uses_real_tokens_and_skips_stopped_runs(tmp_path, monkeypatch):
    from brewery_ai.hardware.calibration import load_samples
    from brewery_ai.models.registry import get_model
    from brewery_ai.train import telemetry
    monkeypatch.setattr(telemetry, 'peak_vram_gb', lambda: 12.0)
    monkeypatch.setattr(telemetry, 'current_gpu_key', lambda: 'rtx4090')
    info = get_model('Qwen/Qwen3-8B')
    job = SimpleNamespace(base_model='Qwen/Qwen3-8B', objective='sft', method='lora',
        data=SimpleNamespace(num_train=960, max_seq_len=1024, train=None), lora=SimpleNamespace(rank=16),
        optim=SimpleNamespace(micro_batch_size=8, optimizer='adamw_torch_fused', epochs=1),
        runtime=SimpleNamespace(gradient_checkpointing=True, precision='bf16', packing=False), grpo=None, image=None)
    log = tmp_path / 'calibration.jsonl'
    done = telemetry.record_calibration(job, info, {'train_runtime': 300.0, 'num_input_tokens_seen': 102528}, path=log)
    assert done.tokens == 102528 and done.basis == 'v2'
    assert done.measured_hours > 0 and done.predicted_hours > 0
    stopped = telemetry.record_calibration(job, info, {'train_runtime': 30.0, 'num_input_tokens_seen': 4096}, path=log, stopped=True)
    assert stopped.measured_hours is None and stopped.tokens == 4096
    assert len(load_samples(log)) == 2


def test_sample_tokens_reports_mean_and_p95(tmp_path):
    import json
    path = tmp_path / 'sft.jsonl'
    rows = [{'messages': [{'role': 'user', 'content': 'hi ' * (20 * (i + 1))}, {'role': 'assistant', 'content': 'ok ' * (20 * (i + 1))}]} for i in range(5)]
    path.write_text(chr(10).join(json.dumps(r) for r in rows), encoding='utf-8')
    stats = est.estimate_sample_tokens(path, 1024)
    assert stats is not None and stats[1] >= stats[0] > 16
    assert est.estimate_tokens_per_sample(path, 1024) == stats[0]


def test_memory_estimate_sizes_activations_from_the_data():
    from brewery_ai.models.registry import get_model
    m = get_model('Qwen/Qwen3-8B')
    full = est.TrainShape(method='lora', objective='sft', seq_len=2048, micro_batch=8, lora_rank=16, optimizer='adamw_8bit', precision='bf16', gradient_checkpointing=True)
    short = est.TrainShape(method='lora', objective='sft', seq_len=2048, micro_batch=8, lora_rank=16, optimizer='adamw_8bit', precision='bf16', gradient_checkpointing=True, sample_tokens=120)
    assert est.estimate_memory(m, full).total_gb > 45
    assert 17 < est.estimate_memory(m, short).total_gb < 24


def test_load_suite_rejects_a_list_in_contains(tmp_path):
    import pytest

    from brewery_ai.train.eval import load_suite
    path = tmp_path / 'suite.yaml'
    path.write_text('name: s' + chr(10) + 'items:' + chr(10) + '  - prompt: hi' + chr(10) + '    expect:' + chr(10) + '      contains: [ready, Ready]' + chr(10), encoding='utf-8')
    with pytest.raises(ValueError):
        load_suite(path)


def test_export_gguf_unsupported_architecture_is_a_plain_error_without_leftovers(tmp_path, monkeypatch):
    import subprocess

    import pytest

    from brewery_ai.models.registry import get_model
    from brewery_ai.train import export as export_mod
    from brewery_ai.train.config import build_job
    run_dir = tmp_path / 'run'
    job, report = build_job(model=get_model('Qwen/Qwen3-8B'), project='t', method='lora', objective='sft', train_path='data/train.jsonl', eval_path=None, num_train=100, vram_gb=80.0)
    job.save(run_dir / 'job.yaml')

    def fake_export(run_dir, out_dir, merge=False):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'config.json').write_text('{}', encoding='utf-8')
        return out_dir

    monkeypatch.setattr(export_mod, 'export_run', fake_export)
    monkeypatch.setattr(export_mod, '_find_llama_cpp', lambda d: (tmp_path / 'convert_hf_to_gguf.py', tmp_path / 'llama-quantize'))
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=1, stdout='', stderr='ERROR:hf-to-gguf:Model QuarkForCausalLM is not supported' + chr(10)))
    with pytest.raises(RuntimeError, match='not supported'):
        export_mod.export_gguf(run_dir, tmp_path / 'out.gguf', quant='F16', llama_cpp_dir=tmp_path, smoke_test=False)
    assert not (run_dir / 'gguf_merge').exists()
    assert not (tmp_path / 'out.f16.gguf').exists()


def test_build_job_accepts_save_steps_override():
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job
    job, report = build_job(model=get_model('stabilityai/stable-diffusion-xl-base-1.0'), project='t', method='lora', objective='sft', train_path='data/images', eval_path=None, num_train=20, vram_gb=16.0, overrides={'save_steps': 10})
    assert not report['errors'], report['errors']
    assert job.runtime.save_steps == 10


def test_token_counter_handles_an_all_ones_mask_dropped_for_compile():
    import pytest
    import torch
    from transformers import Trainer

    from brewery_ai.train.compile_safe import make_compile_safe_trainer_class
    from brewery_ai.train.data import NoPadMaskCollator, PadCollator
    if not hasattr(Trainer, '_track_num_input_tokens'):
        pytest.skip('this transformers has no token counter')
    collator = NoPadMaskCollator(PadCollator(0, pad_to_multiple_of=None))
    batch = collator([{'input_ids': [5, 6, 7], 'labels': [5, 6, 7]}, {'input_ids': [8, 9, 10], 'labels': [8, 9, 10]}])
    assert batch['attention_mask'] is None
    trainer_cls = make_compile_safe_trainer_class()
    t = object.__new__(trainer_cls)
    t.args = SimpleNamespace(include_num_input_tokens_seen='non_padding', device=torch.device('cpu'))
    t.model = SimpleNamespace(main_input_name='input_ids')
    t.processing_class = SimpleNamespace(pad_token_id=0)
    t.state = SimpleNamespace(num_input_tokens_seen=0)
    t.accelerator = SimpleNamespace(gather=lambda x: x)
    t._track_num_input_tokens(batch)
    assert t.state.num_input_tokens_seen == 6
    padded = {'input_ids': torch.tensor([[5, 6, 0], [7, 8, 9]]), 'attention_mask': torch.tensor([[1, 1, 0], [1, 1, 1]])}
    t._track_num_input_tokens(padded)
    assert t.state.num_input_tokens_seen == 11


def test_load_from_checkpoint_unwraps_a_compiled_model(monkeypatch):
    import pytest
    from transformers import Trainer

    from brewery_ai.train.compile_safe import make_compile_safe_trainer_class
    if not hasattr(Trainer, '_load_from_checkpoint'):
        pytest.skip('this transformers has no _load_from_checkpoint')
    calls = []
    monkeypatch.setattr(Trainer, '_load_from_checkpoint', lambda self, ckpt, model=None: calls.append((ckpt, model)))
    inner = SimpleNamespace(name='inner')
    trainer_cls = make_compile_safe_trainer_class()
    t = object.__new__(trainer_cls)
    t.model = SimpleNamespace(_orig_mod=inner)
    t._load_from_checkpoint('ckpt-dir')
    assert calls == [('ckpt-dir', inner)]
    t.model = inner
    t._load_from_checkpoint('ckpt-dir')
    assert calls[-1] == ('ckpt-dir', None)  
