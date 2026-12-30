"""LoRA variants: PiSSA/OLORA init, VeRA, LoRA+ param groups, QLoRA quant gating and validation."""

import types

import pytest
import torch
from pydantic import ValidationError

from brewery_ai.models.registry import get_model
from brewery_ai.train.config import LoraSettings, RuntimeSettings, build_job
from brewery_ai.train.model import apply_lora, loraplus_param_groups, nvfp4_weight_support


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    return LlamaForCausalLM(cfg)


def _job(**lora_kwargs):
    return types.SimpleNamespace(lora=LoraSettings(**lora_kwargs), runtime=RuntimeSettings())


def test_lora_init_pissa_and_olora_apply_and_train():
    info = get_model("Qwen/Qwen3-8B")
    for init in ("pissa", "olora"):
        peft_model = apply_lora(_tiny_llama(), _job(rank=4, alpha=8, init=init), info)
        ids = torch.randint(0, 64, (1, 8))
        peft_model(input_ids=ids, labels=ids).loss.backward()
        assert sum(p.numel() for p in peft_model.parameters() if p.requires_grad) > 0


def test_vera_variant_applies_and_trains():
    info = get_model("Qwen/Qwen3-8B")
    peft_model = apply_lora(_tiny_llama(), _job(rank=4, alpha=8, variant="vera"), info)
    ids = torch.randint(0, 64, (1, 8))
    peft_model(input_ids=ids, labels=ids).loss.backward()
    assert sum(p.numel() for p in peft_model.parameters() if p.requires_grad) > 0


def test_loraplus_gives_the_up_projection_a_higher_learning_rate():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = Block()
            self.head = torch.nn.Linear(2, 2)

    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loraplus_param_groups(model, opt, 4.0)
    assert {g["lr"] for g in opt.param_groups} == {1e-3, 4e-3}
    names = {id(p): n for n, p in model.named_parameters()}
    up = [p for g in opt.param_groups if g["lr"] == 4e-3 for p in g["params"]]
    assert up and all(".lora_B." in names[id(p)] for p in up)
    assert loraplus_param_groups(model, opt, 1.0) is opt


def test_validation_rejects_bad_lora_variant_combinations():
    model = get_model("Qwen/Qwen3-8B")
    with pytest.raises(ValidationError):
        LoraSettings(loraplus_lr_ratio=0.5)
    _, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"lora_variant": "vera", "use_dora": True})
    assert any("VeRA" in e for e in report["errors"])
    _, report = build_job(model=model, project="t", method="lora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"qlora_quant": "nvfp4"})
    assert any("QLoRA" in e for e in report["errors"])


def test_build_job_plumbs_the_new_lora_settings():
    model = get_model("Qwen/Qwen3-8B")
    job, report = build_job(model=model, project="t", method="qlora", objective="sft", train_path="data/train.jsonl", eval_path=None, num_train=1000, vram_gb=80.0, overrides={"lora_init": "pissa", "loraplus_lr_ratio": 4.0, "qlora_quant": "nvfp4"})
    assert not report["errors"]
    assert job.lora.init == "pissa" and job.lora.loraplus_lr_ratio == 4.0 and job.lora.quant == "nvfp4"


def test_nvfp4_weight_support_gates_on_blackwell(monkeypatch):
    from brewery_ai.train import model as tmodel

    monkeypatch.setattr(tmodel.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tmodel.torch.cuda, "get_device_capability", lambda i=0: (8, 0))
    ok, reason = nvfp4_weight_support()
    assert not ok and "10.0" in reason
