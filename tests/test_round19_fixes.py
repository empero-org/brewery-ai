"""Round-19 findings: round-18 Low 6-11 and roadmap Low 6-12."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from brewery_ai.models.registry import get_model
from brewery_ai.train import runner
from brewery_ai.train.config import build_job


def _make_job(**overrides):
    model = get_model("Qwen/Qwen3-0.6B")
    job, report = build_job(
        model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl",
        eval_path=None, num_train=100, vram_gb=12, bf16=True, overrides=overrides,
    )
    return job, report


# --- round-18 Low 6: estimate on a directory ------------------------------------------------


def test_resolve_data_file_ignores_a_directory(tmp_path):
    from brewery_ai.cli import _resolve_data_file

    (tmp_path / "data" / "train.jsonl").mkdir(parents=True)
    job = SimpleNamespace(data=SimpleNamespace(train="data/train.jsonl"))
    assert _resolve_data_file(job, tmp_path) is None


# --- round-18 Low 7: num_train / num_eval ---------------------------------------------------


def test_cap_items_honours_num_train_and_num_eval():
    assert runner._cap_items([1, 2, 3, 4, 5], 4) == [1, 2, 3, 4]
    assert runner._cap_items([1, 2, 3], None) == [1, 2, 3]
    assert runner._cap_items([1, 2, 3], 10) == [1, 2, 3]


# --- round-18 Low 8: eval settings without eval data ---------------------------------------


def test_validate_job_warns_when_eval_settings_have_no_eval_data():
    job, report = _make_job(eval_steps=2, best_checkpoint=True, early_stop_patience=1)
    assert not report["errors"]
    warnings = " ".join(report["warnings"])
    assert "eval_steps" in warnings and "no eval data" in warnings
    assert "best_checkpoint" in warnings
    assert "early_stop_patience" in warnings


# --- round-18 Low 9: prompt field -----------------------------------------------------------


def test_prompt_text_extracts_the_prompt_string():
    from brewery_ai.train.infer import _prompt_text

    assert _prompt_text("What is 2+2?") == "What is 2+2?"
    assert _prompt_text({"prompt": "What is 2+2?"}) == "What is 2+2?"
    assert _prompt_text({"messages": [{"role": "user", "content": "hi"}]}) == "hi"
    assert _prompt_text([{"role": "user", "content": "yo"}]) == "yo"


# --- round-18 Low 10: watch --follow flushes ------------------------------------------------


def test_watch_default_output_flushes(monkeypatch, tmp_path):
    from brewery_ai.ui import watch as w

    calls = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: calls.append((a, k)))
    assert w.watch(tmp_path / "r") == 0
    assert calls and calls[0][1].get("flush") is True


# --- round-18 Low 11: invalid override values -----------------------------------------------


@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({"lora_rank": 0}, "rank"),
        ({"epochs": 0}, "epochs"),
        ({"loraplus_lr_ratio": 0.5}, "loraplus_lr_ratio"),
        ({"max_seq_len": -1}, "max_seq_len"),
        ({"eval_steps": 0}, "eval_steps"),
        ({"save_steps": 0}, "save_steps"),
        ({"early_stop_patience": -1}, "early_stop_patience"),
    ],
)
def test_build_job_reports_invalid_override_values_instead_of_raising(overrides, needle):
    job, report = _make_job(**overrides)
    assert any("invalid override" in e and needle in e for e in report["errors"]), report["errors"]


# --- roadmap Low 7: plain message for OOM (no traceback) ------------------------------------


def test_report_failure_prints_a_plain_message_for_oom(capsys):
    class OutOfMemoryError(RuntimeError):
        pass

    kind, hint = runner._report_failure(OutOfMemoryError("CUDA out of memory"), "torch.cuda.OutOfMemoryError: CUDA out of memory")
    captured = capsys.readouterr()
    assert kind == "oom"
    assert "Traceback" not in captured.out and "Traceback" not in captured.err
    assert "hint:" in captured.out and "out of memory" in hint.lower()


def test_report_failure_keeps_the_traceback_for_unknown_errors(capsys):
    kind, _ = runner._report_failure(ValueError("boom"), "Traceback (most recent call last):\nValueError: boom")
    captured = capsys.readouterr()
    assert kind == "error" and "Traceback" in captured.err


# --- roadmap Low 8: nvfp4 fallback recorded -------------------------------------------------


def test_load_model_records_the_quant_actually_used(monkeypatch):
    import transformers

    from brewery_ai.train import model as tmodel

    info = get_model("Qwen/Qwen3-0.6B")
    monkeypatch.setattr(tmodel, "nvfp4_weight_support", lambda: (False, "no mslk"))
    monkeypatch.setattr(tmodel, "device_info", lambda: {"device": "cuda"})
    monkeypatch.setattr(tmodel, "resolve_attention", lambda requested, model_info: "sdpa")

    class FakeModel:
        config = SimpleNamespace(use_cache=True)

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(lambda cls, *a, **k: FakeModel()))
    model = tmodel.load_model(info, "qlora", "bf16", quant="nvfp4")
    assert model._brewery_quant == "nf4"


# --- roadmap Low 9: test writes JSONL like candidates ---------------------------------------


def test_main_test_writes_jsonl(tmp_path, monkeypatch):
    from brewery_ai.train import infer

    monkeypatch.setattr(infer, "_load_run_job", lambda run_dir: SimpleNamespace(modality="text"))
    monkeypatch.setattr(infer, "generate", lambda *a, **k: [{"prompt": "hi", "messages": [], "finetuned": "yo"}, {"prompt": "bye", "messages": [], "finetuned": "later"}])
    out = tmp_path / "out.jsonl"
    assert infer.main_test(tmp_path, None, str(out), False, None, False, 8) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["prompt"] == "hi"


# --- roadmap Low 10: reject an attention kernel this GPU cannot run -------------------------


def test_validate_job_rejects_an_attention_kernel_this_gpu_cannot_run(monkeypatch):
    import torch

    from brewery_ai.hardware import kernels

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(kernels, "attention_support", lambda attn: (False, "flex_attention fails at the first step on consumer Blackwell"))
    job, report = _make_job(attn_implementation="flex_attention")
    assert any("flex_attention" in e and "not available here" in e for e in report["errors"])


# --- roadmap Low 12: deterministic flag -----------------------------------------------------


def test_deterministic_runtime_flag_is_applied(monkeypatch):
    import torch

    job, report = _make_job(deterministic=True)
    assert not report["errors"] and job.runtime.deterministic is True
    called = []
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda flag: called.append(flag))
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    runner._apply_determinism(job)
    assert called == [True]
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
