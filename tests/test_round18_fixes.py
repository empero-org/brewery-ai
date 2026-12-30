"""Round-18 findings 1-5: early stop without best_checkpoint, embedding export, template fields, compile_mode."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from brewery_ai import model_profiles as MP  # type: ignore[attr-defined]
from brewery_ai.models.registry import get_model
from brewery_ai.models.schema import ModelProfile
from brewery_ai.train import export  # type: ignore[attr-defined]
from brewery_ai.train.config import build_job
from brewery_ai.train.runner import training_arguments

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def _text_job(tmp_path, **overrides):
    m = get_model("Qwen/Qwen3-0.6B")
    job, report = build_job(model=m, project="t", method="lora", objective="sft", train_path=str(tmp_path / "d.jsonl"), eval_path=None, num_train=100, vram_gb=12, bf16=True, overrides=overrides)
    assert not report["errors"], report
    return job


def _embedding_job():
    m = get_model(EMBED_MODEL)
    job, report = build_job(
        model=m, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=16, bf16=False,
        overrides={"max_seq_len": 64, "effective_batch": 8, "micro_batch_size": 4, "epochs": 2, "learning_rate": 2e-4},
    )
    assert not report["errors"], report["errors"]
    return job


def _embedding_run(tmp_path):
    import torch
    from safetensors.torch import save_file

    run_dir = tmp_path / "run"
    (run_dir / "final").mkdir(parents=True)
    _embedding_job().save(run_dir / "job.yaml")
    (run_dir / "final" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": EMBED_MODEL}), encoding="utf-8")
    save_file({"lora_A": torch.ones(2, 2)}, str(run_dir / "final" / "adapter_model.safetensors"))
    (run_dir / "final" / "embedding_config.json").write_text(json.dumps({"pooling": "last", "normalize": True}), encoding="utf-8")
    return run_dir


# --- 1. early_stop_patience without best_checkpoint ------------------------------------------------


def test_early_stop_without_best_checkpoint_sets_metric_for_best_model(tmp_path):
    from transformers import EarlyStoppingCallback

    job = _text_job(tmp_path, early_stop_patience=2)
    kw = training_arguments(job, tmp_path, "bf16", 100, True)
    assert kw.load_best_model_at_end is False  # best_checkpoint stays off
    assert kw.metric_for_best_model == "eval_loss" and kw.greater_is_better is False
    # the callback's on_train_begin assertion must pass with these arguments
    EarlyStoppingCallback(early_stopping_patience=2).on_train_begin(kw, SimpleNamespace(global_step=0), SimpleNamespace())


def test_no_metric_for_best_model_without_early_stop_or_best_checkpoint(tmp_path):
    kw = training_arguments(_text_job(tmp_path), tmp_path, "bf16", 100, True)
    assert kw.metric_for_best_model is None


# --- 2/3. embedding export --------------------------------------------------------------------------


def test_embedding_adapter_export_includes_embedding_config(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "copy_license_files", lambda *a, **k: [])
    run_dir = _embedding_run(tmp_path)
    result = export.export_run(run_dir, tmp_path / "out")
    assert result["kind"] == "adapter"
    assert "embedding_config.json" in result["files"]
    assert json.loads((tmp_path / "out" / "embedding_config.json").read_text())["pooling"] == "last"


def test_embedding_merge_uses_the_encoder_and_copies_embedding_config(tmp_path, monkeypatch):
    import transformers
    from peft import PeftModel

    monkeypatch.setattr(export, "copy_license_files", lambda *a, **k: [])
    run_dir = _embedding_run(tmp_path)
    calls: dict[str, str] = {}

    class FakeModel:
        def save_pretrained(self, out, **kw):
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "config.json").write_text("{}", encoding="utf-8")

    class FakeTok:
        def save_pretrained(self, out):
            calls["tok_saved"] = str(out)

    def fake_auto(model_id, **kw):
        calls["loader"] = "AutoModel"
        calls["base"] = str(model_id)
        return FakeModel()

    def fake_causal(model_id, **kw):
        calls["loader"] = "AutoModelForCausalLM"
        return FakeModel()

    def fake_tok(src, **kw):
        calls["tok_src"] = str(src)
        return FakeTok()

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", staticmethod(fake_auto))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(fake_causal))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(fake_tok))
    monkeypatch.setattr(PeftModel, "from_pretrained", classmethod(lambda cls, base, adapter: SimpleNamespace(merge_and_unload=lambda: FakeModel())))

    result = export.export_run(run_dir, tmp_path / "out", merge=True)
    assert result["kind"] == "merged"
    assert calls["loader"] == "AutoModel"  # the encoder backbone, not a causal LM
    assert calls["tok_src"] == EMBED_MODEL  # final/ has no tokenizer: fall back to the base model
    assert "embedding_config.json" in result["files"]


# --- 4. profiles template ---------------------------------------------------------------------------


def test_template_variant_has_architecture_fields():
    profile = ModelProfile.model_validate(yaml.safe_load(MP.template_yaml()))
    v = profile.variants[0]
    assert v.vocab and v.layers and v.hidden  # required by test_every_variant_is_consistent for text models
    assert v.intermediate and v.heads and v.kv_heads and v.head_dim


# --- 5. compile_mode validation ---------------------------------------------------------------------


def test_compile_mode_is_validated_at_build(tmp_path):
    m = get_model("Qwen/Qwen3-0.6B")

    def build(mode):
        job, report = build_job(model=m, project="t", method="lora", objective="sft", train_path=str(tmp_path / "d.jsonl"), eval_path=None, num_train=100, vram_gb=12, bf16=True, overrides={"compile": True, "compile_mode": mode})
        return report["errors"]

    assert any("unknown compile_mode 'bogus'" in e for e in build("bogus"))
    for mode in ("default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"):
        assert not build(mode), mode
