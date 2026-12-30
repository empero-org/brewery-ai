"""Round-16 optimisation sweep: the defaults and guards that came out of it.

Measured on a DGX Spark (GB10, 121.6 GB):
- gradient checkpointing costs ~20-28% throughput and is only needed when the run does not
  fit without it (0.6B 2439 -> 2932 tok/s, 14B 269 -> 358);
- torch.compile is slower than eager below ~1000 tokens per step (610 tok/s at micro 8 x
  55-token rows vs 3261 without compile; 3972 vs 3233 at micro 32);
- a CUDA-graph failure (compile_mode: reduce-overhead) was filed under error_kind "nan"
  because the path /home/nancy/... contains "nan".
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from brewery_ai.models.registry import get_model
from brewery_ai.train.config import build_job
from brewery_ai.train.runner import COMPILE_MIN_TOKENS_PER_STEP, compile_tokens_per_step
from brewery_ai.train.status import classify_error


def test_classify_error_names_cuda_graphs_and_ignores_nan_in_a_path():
    text = (
        "RuntimeError: Error: accessing gradient tensor output of CUDAGraphs that has been "
        'overwritten by a subsequent run. Stack trace: File "/home/nancy/brewery-spark/x.py"'
    )
    kind, hint = classify_error(text)
    assert kind == "compile" and "reduce-overhead" in hint
    # a real NaN loss is still classified as nan
    assert classify_error("ValueError: loss became nan at step 3")[0] == "nan"
    # ... but a path that merely contains "nan" is not a NaN loss
    assert classify_error('File "/home/nancy/x.py" line 3 in loss') [0] != "nan"


def test_compile_tokens_per_step_and_the_threshold():
    job = SimpleNamespace(optim=SimpleNamespace(micro_batch_size=8))
    items = [SimpleNamespace(num_tokens=55)] * 10
    assert compile_tokens_per_step(job, items) == 440
    assert compile_tokens_per_step(job, []) is None
    assert 440 < COMPILE_MIN_TOKENS_PER_STEP
    wide = SimpleNamespace(optim=SimpleNamespace(micro_batch_size=32))
    assert compile_tokens_per_step(wide, items) == 1760 >= COMPILE_MIN_TOKENS_PER_STEP


def test_build_job_turns_gradient_checkpointing_off_when_it_fits():
    job, report = build_job(
        model=get_model("Qwen/Qwen3-0.6B"), project="t", method="lora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=121.6,
        overrides={"max_seq_len": 1024, "epochs": 1},
    )
    assert not report["errors"], report["errors"]
    assert job.runtime.gradient_checkpointing is False
    assert report["fit"]["gradient_checkpointing"] is False
    assert any("gradient checkpointing turned off" in w for w in report["warnings"])


def test_build_job_keeps_gradient_checkpointing_when_the_user_asks_for_it():
    job, report = build_job(
        model=get_model("Qwen/Qwen3-0.6B"), project="t", method="lora", objective="sft",
        train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=121.6,
        overrides={"max_seq_len": 1024, "epochs": 1, "gradient_checkpointing": True},
    )
    assert not report["errors"], report["errors"]
    assert job.runtime.gradient_checkpointing is True


def test_estimate_sample_tokens_reads_user_only_rows(tmp_path):
    from brewery_ai.hardware.estimate import estimate_sample_tokens

    data = tmp_path / "train.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": "hi " * 20}]}) for _ in range(5)), encoding="utf-8")
    stats = estimate_sample_tokens(data, 1024)
    assert stats is not None and stats[0] > 0
