from __future__ import annotations

import json
import random
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from brewery_ai.etf.curate import _record_flags, heuristic_score
from brewery_ai.models.moderation import ModerationVerdict, archive_profile
from brewery_ai.train import infer
from brewery_ai.train import model as tmodel
from brewery_ai.train.checkpoint import latest_checkpoint, restore_rng_state
from brewery_ai.train.data import _prompt_messages
from brewery_ai.train.image import _load_lora_weights
from brewery_ai.train.mlx import run_mlx_job
from brewery_ai.verifiers import ExactMatchVerifier


def _marker(path, step: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")


def test_hf_trainer_rng_state_is_accepted_and_restored(tmp_path):
    ckpt = tmp_path / "checkpoints" / "checkpoint-1"
    _marker(ckpt, 1)
    save_file({"weight": torch.zeros(1)}, str(ckpt / "model.safetensors"))
    torch.save({"state": {}, "param_groups": [{}]}, ckpt / "optimizer.pt")
    torch.save({}, ckpt / "scheduler.pt")
    random.seed(7)
    torch.manual_seed(7)
    np.random.seed(7)
    hf_rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": None,
    }
    torch.save(hf_rng, ckpt / "rng_state.pth")

    assert latest_checkpoint(tmp_path, require_training_state=True) == str(ckpt)

    expected_random = random.random()
    expected_torch = torch.rand(3)
    expected_numpy = np.random.rand()
    random.random()
    torch.rand(3)
    np.random.rand()
    restore_rng_state(hf_rng)
    assert random.random() == expected_random
    assert torch.equal(torch.rand(3), expected_torch)
    assert np.random.rand() == expected_numpy


def test_qlora_uses_uint8_quant_storage(monkeypatch):
    captured: dict[str, object] = {}

    class FakeModel:
        config = types.SimpleNamespace(use_cache=True)

    class FakeBNB:
        def __init__(self, **kwargs):
            captured["bnb"] = kwargs

    def fake_from_pretrained(*args, **kwargs):
        captured["kwargs"] = kwargs
        return FakeModel()

    monkeypatch.setattr(tmodel, "device_info", lambda: {"device": "cuda"})
    monkeypatch.setattr(tmodel, "resolve_attention", lambda *a, **k: None)
    monkeypatch.setattr(tmodel, "load_extra_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(tmodel, "_check_download_space", lambda *a, **k: None)
    monkeypatch.setattr("transformers.BitsAndBytesConfig", FakeBNB)
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", staticmethod(fake_from_pretrained))
    info = types.SimpleNamespace(id="base/model", profile=types.SimpleNamespace(loading={}))
    tmodel.load_model(info, "qlora", "fp32")
    assert captured["bnb"]["bnb_4bit_quant_storage"] is torch.uint8


def test_load_finetuned_loads_qlora_base_in_4bit(monkeypatch):
    job = types.SimpleNamespace(method="qlora", lora=types.SimpleNamespace(quant="nf4"), init_from=None)
    info = types.SimpleNamespace(id="base/model")
    tok = object()
    calls: dict[str, object] = {}

    class FakeModel:
        config = types.SimpleNamespace(use_cache=False)

        def eval(self):
            return self

    monkeypatch.setattr(infer, "load_run_tokenizer", lambda run_dir: (job, info, tok))
    monkeypatch.setattr(infer, "configure_generation_cache", lambda *a, **k: None)
    monkeypatch.setattr("brewery_ai.train.runner.resolve_start", lambda *a, **k: None)
    monkeypatch.setattr(tmodel, "resolve_precision", lambda *a, **k: "bf16")

    def fake_load_model(model_info, method, precision, source=None, quant="nf4"):
        calls.update(method=method, source=source, quant=quant)
        return FakeModel()

    monkeypatch.setattr(tmodel, "load_model", fake_load_model)
    monkeypatch.setattr("peft.PeftModel.from_pretrained", staticmethod(lambda base, final: FakeModel()))
    _job, _info, _tok, model, is_adapter = infer.load_finetuned(Path("/tmp/run"))
    assert is_adapter is True
    assert calls == {"method": "qlora", "source": "base/model", "quant": "nf4"}
    assert model.config.use_cache is True


def test_grpo_prompt_keeps_earlier_assistant_turns():
    record = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "final"},
        ]
    }
    assert _prompt_messages(record) == [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]


def test_numeric_verifier_compares_values():
    assert ExactMatchVerifier(expected="42", numeric=True).verify("", "42.0") == 1.0
    assert ExactMatchVerifier(expected="42", numeric=True).verify("", "41") == 0.0


def test_active_selection_uses_assistant_text():
    record = {
        "messages": [
            {"role": "user", "content": "a very long prompt that should not hide the answer"},
            {"role": "assistant", "content": "ok"},
        ]
    }
    assert "too_short" in _record_flags(record)
    assert heuristic_score(record) < 1.0


def test_plain_adapter_export_fails_on_adapter_audit_error(tmp_path, monkeypatch):
    import brewery_ai.train.export as export_mod
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    monkeypatch.setattr(export_mod, "copy_license_files", lambda *a, **k: [])
    model = get_model("meta-llama/Llama-3.2-1B-Instruct")
    job, _ = build_job(
        model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl",
        eval_path=None, num_train=10, vram_gb=80.0,
    )
    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    (run_dir / "final" / "adapter_config.json").write_text("{}", encoding="utf-8")
    job.save(run_dir / "job.yaml")
    with pytest.raises(ValueError, match="adapter audit failed"):
        export_mod.export_run(run_dir, tmp_path / "out")


def test_moderation_archive_sanitizes_family(tmp_path, monkeypatch):
    monkeypatch.setattr("brewery_ai.models.moderation.archive_dir", lambda: tmp_path)
    profile = {"family": "../../escape", "display_name": "x"}
    path = archive_profile(profile, ModerationVerdict(accepted=True, reasons=[], warnings=[]))
    assert path.parent == tmp_path / "escape"
    assert tmp_path in path.parents


def test_image_lora_checkpoint_restores_prefixed_weights(tmp_path):
    class FakeTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora = torch.nn.Parameter(torch.zeros(2))

    transformer = FakeTransformer()
    save_file({"transformer.lora": torch.ones(2)}, str(tmp_path / "pytorch_lora_weights.safetensors"))
    _load_lora_weights(transformer, tmp_path)
    assert torch.equal(transformer.lora, torch.ones(2))


def test_mlx_rejects_resume_instead_of_restarting(tmp_path):
    with pytest.raises(RuntimeError, match="does not support --resume"):
        run_mlx_job(types.SimpleNamespace(), tmp_path, None, resume=True)


def test_eval_vllm_skips_model_load_and_reports_truncation(tmp_path, monkeypatch):
    import brewery_ai.train.eval as eval_mod
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.config import build_job

    model = get_model("Qwen/Qwen3-0.6B")
    job, _ = build_job(
        model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl",
        eval_path=None, num_train=10, vram_gb=80.0,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    job.save(run_dir / "job.yaml")
    suite = {"name": "s", "items": [{"prompt": "a", "expect": {"contains": "42"}}, {"prompt": "b", "expect": {"contains": "7"}}]}
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text("name: s\nitems: []\n", encoding="utf-8")
    info = types.SimpleNamespace(sampling=lambda *a, **k: {}, chat_format_dict=lambda: {})
    monkeypatch.setenv("BREWERY_VLLM", "1")
    monkeypatch.setattr("brewery_ai.train.vllm_backend.vllm_available", lambda: True)
    monkeypatch.setattr(eval_mod, "load_suite", lambda path: suite)
    monkeypatch.setattr(infer, "load_run_tokenizer", lambda path: (job, info, object()))
    monkeypatch.setattr(infer, "load_finetuned", lambda path: (_ for _ in ()).throw(AssertionError("model loaded")))
    monkeypatch.setattr("brewery_ai.train.model.stop_token_ids", lambda *a, **k: [])
    monkeypatch.setattr(eval_mod, "_vllm_answers", lambda *a, **k: [
        {"text": "42", "finish_reason": "length", "token_count": 5},
        {"text": "7", "finish_reason": "stop", "token_count": 1},
    ])
    summary = eval_mod.run_eval(run_dir, suite_path, out="nested/eval.jsonl", summary_out="nested/summary.json")
    assert summary["suite_items"] == 2
    assert summary["items_truncated"] is False
    rows = [json.loads(line) for line in (run_dir / "nested" / "eval.jsonl").read_text().splitlines()]
    assert rows[0]["truncated"] is True and rows[0]["finish_reason"] == "length"
    assert rows[1]["truncated"] is False and rows[1]["finish_reason"] == "stop"


def test_image_checkpoint_saves_exact_state(tmp_path):
    from brewery_ai.train.checkpoint import (
        add_checkpoint_entry,
        get_current_version,
        latest_checkpoint,
        set_current_version,
        version_for_checkpoint,
    )
    from brewery_ai.train.image import _save_image_checkpoint

    class FakePipe:
        @classmethod
        def save_lora_weights(cls, save_directory, transformer_lora_layers=None, **kwargs):
            save_file(transformer_lora_layers, str(Path(save_directory) / "pytorch_lora_weights.safetensors"))

    transformer = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(transformer.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    job = types.SimpleNamespace(family="qwen_image", base_model="base/model")
    _save_image_checkpoint(
        FakePipe, transformer, tmp_path, 1, optimizer, scheduler,
        lambda model: {"lora": torch.ones(2)}, "qwen_image_21", job,
        random.Random(1), 0.5, "hash", add_checkpoint_entry, version_for_checkpoint,
        get_current_version, set_current_version,
    )
    assert latest_checkpoint(tmp_path, require_training_state=True) == str(tmp_path / "checkpoints" / "checkpoint-1")
    assert get_current_version(tmp_path) == "qwen_image:base/model@1.0.0"


def test_eval_vllm_full_model_serves_final_weights(tmp_path, monkeypatch):
    import brewery_ai.train.eval as eval_mod

    run_dir = tmp_path / "run"
    final = run_dir / "final"
    final.mkdir(parents=True)
    job = types.SimpleNamespace(method="full", lora=None, init_from=None)
    info = types.SimpleNamespace(id="base/model")
    tok = types.SimpleNamespace(apply_chat_template=lambda *a, **k: "prompt")
    captured: dict[str, object] = {}
    monkeypatch.setattr("brewery_ai.train.vllm_backend.make_llm", lambda model_id, **kw: captured.update(model_id=model_id) or object())
    monkeypatch.setattr(
        "brewery_ai.train.vllm_backend.generate_batch_details",
        lambda *a, **k: [{"text": "ok", "finish_reason": "stop", "token_count": 1}],
    )
    rows = eval_mod._vllm_answers(run_dir, job, info, tok, [{"prompt": "hi"}], {}, {}, [], False)
    assert captured["model_id"] == str(final)
    assert rows[0]["text"] == "ok"

def test_eval_vllm_honours_max_new_tokens_override(tmp_path, monkeypatch):
    import brewery_ai.train.eval as eval_mod

    run_dir = tmp_path / "run"
    job = types.SimpleNamespace(method="full", lora=None, init_from=None)
    info = types.SimpleNamespace(id="base/model")
    tok = types.SimpleNamespace(apply_chat_template=lambda *a, **k: "prompt")
    captured: dict[str, object] = {}
    monkeypatch.setattr("brewery_ai.train.vllm_backend.make_llm", lambda *a, **kw: object())
    monkeypatch.setattr(
        "brewery_ai.train.vllm_backend.generate_batch_details",
        lambda *a, **k: captured.update(max_new_tokens=k.get("max_new_tokens")) or [{"text": "ok", "finish_reason": "stop", "token_count": 1}],
    )
    eval_mod._vllm_answers(run_dir, job, info, tok, [{"prompt": "hi", "max_new_tokens": 16}], {}, {}, [], False, max_new_tokens=64)
    assert captured["max_new_tokens"] == [64]
    eval_mod._vllm_answers(run_dir, job, info, tok, [{"prompt": "hi", "max_new_tokens": 16}], {}, {}, [], False)
    assert captured["max_new_tokens"] == [16]
