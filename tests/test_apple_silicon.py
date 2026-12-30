"""Apple Silicon: MLX quantized LoRA and GRPO stubs, MPS support probe and the compile guard."""

import json
import sys
import types

import pytest
import torch

from brewery_ai.hardware.kernels import mps_support
from brewery_ai.train import mlx as mlx_mod
from brewery_ai.train.runner import compile_enabled


def _etf(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + chr(10), encoding="utf-8")
    return path


def test_mlx_validate_raises_without_mlx():
    assert mlx_mod.mlx_available() is False
    with pytest.raises(RuntimeError, match="Apple Silicon"):
        mlx_mod.validate_mlx_request("some/model")


def test_mlx_quantized_lora_passes_the_quantized_flag(monkeypatch, tmp_path):
    calls = {}

    def fake_load(model_id, **kw):
        calls["load"] = (model_id, kw)
        return "model", "tok"

    class FakeModelConfig:
        __dataclass_fields__ = {k: None for k in ("model", "adapter_path", "fine_tune_type", "num_layers", "iters", "learning_rate", "batch_size", "dataset", "train", "quantized")}

        def __init__(self, **kw):
            calls["cfg"] = kw

    def fake_train(model, tokenizer, cfg, train=True):
        calls["train"] = True

    monkeypatch.setattr(mlx_mod, "HAS_MLX", True)
    monkeypatch.setattr(mlx_mod, "mlx_load", fake_load, raising=False)
    monkeypatch.setattr(mlx_mod, "ModelConfig", FakeModelConfig, raising=False)
    monkeypatch.setattr(mlx_mod, "mlx_lora_train", fake_train, raising=False)
    out = mlx_mod.mlx_lora_train_run("m", str(_etf(tmp_path)), str(tmp_path / "out"), quantize=True)
    assert calls["load"][1] == {"quantized": True}
    assert calls["cfg"]["quantized"] is True
    assert out["quantized"] is True and out["backend"] == "mlx"


def test_mlx_grpo_reports_a_missing_trainer(monkeypatch, tmp_path):
    monkeypatch.setattr(mlx_mod, "HAS_MLX", True)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.ModuleType("mlx_lm"))
    with pytest.raises(RuntimeError, match="GRPO"):
        mlx_mod.mlx_grpo_train_run("m", str(_etf(tmp_path)), str(tmp_path / "out"))


def test_mlx_grpo_runs_the_entry_point(monkeypatch, tmp_path):
    calls = {}

    def fake_run(**kw):
        calls.update(kw)

    pkg = types.ModuleType("mlx_lm")
    grpo = types.ModuleType("mlx_lm.grpo")
    grpo.run = fake_run
    pkg.grpo = grpo
    monkeypatch.setattr(mlx_mod, "HAS_MLX", True)
    monkeypatch.setitem(sys.modules, "mlx_lm", pkg)
    monkeypatch.setitem(sys.modules, "mlx_lm.grpo", grpo)
    out = mlx_mod.mlx_grpo_train_run("m", str(_etf(tmp_path)), str(tmp_path / "out"), iters=7, group_size=2)
    assert out["backend"] == "mlx-grpo"


def test_mps_support_reports_unavailable_here():
    info = mps_support()
    assert set(info) == {"available", "bf16", "compile"}
    if not torch.backends.mps.is_available():
        assert info["available"] is False


def test_compile_is_skipped_on_mps(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends, "mps", types.SimpleNamespace(is_available=lambda: True))
    with caplog.at_level("WARNING"):
        assert compile_enabled(types.SimpleNamespace(compile=True)) is False
    assert any("MPS" in r.message for r in caplog.records)


def test_compile_enabled_on_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert compile_enabled(types.SimpleNamespace(compile=True)) is True
    assert compile_enabled(types.SimpleNamespace(compile=False)) is False
