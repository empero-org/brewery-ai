"""Liger fused kernels: opt-in patching, stub-module fallbacks and the chunked-CE routing."""

import sys
import types

from brewery_ai.train import model as tmodel
from brewery_ai.train.runner import trainer_class_for


class _FakeConfig:
    model_type = "llama"


class _FakeModel:
    config = _FakeConfig()


def _stub_liger(monkeypatch, fn):
    pkg = types.ModuleType("liger_kernel")
    mod = types.ModuleType("liger_kernel.transformers")
    mod.apply_liger_kernel_to_llama = fn
    pkg.transformers = mod
    monkeypatch.setitem(sys.modules, "liger_kernel", pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", mod)


def test_apply_liger_passes_all_four_kernels_and_the_model(monkeypatch):
    calls = {}

    def fake(model=None, fused_linear_cross_entropy=False, rms_norm=False, rope=False, swiglu=False):
        calls.update(model=model, fused_linear_cross_entropy=fused_linear_cross_entropy, rms_norm=rms_norm, rope=rope, swiglu=swiglu)

    monkeypatch.setattr(tmodel, "liger_available", lambda: True)
    _stub_liger(monkeypatch, fake)
    model = _FakeModel()
    assert tmodel.apply_liger(model) is True
    assert calls == {"model": model, "fused_linear_cross_entropy": True, "rms_norm": True, "rope": True, "swiglu": True}


def test_apply_liger_only_passes_arguments_the_patch_accepts(monkeypatch):
    calls = {}

    def old_style(model=None, rms_norm=False):
        calls.update(model=model, rms_norm=rms_norm)

    monkeypatch.setattr(tmodel, "liger_available", lambda: True)
    _stub_liger(monkeypatch, old_style)
    model = _FakeModel()
    assert tmodel.apply_liger(model) is True
    assert calls == {"model": model, "rms_norm": True}


def test_apply_liger_warns_for_an_unknown_architecture(monkeypatch, caplog):
    monkeypatch.setattr(tmodel, "liger_available", lambda: True)
    _stub_liger(monkeypatch, lambda **kw: None)

    class Other:
        class config:
            model_type = "something_new"

    with caplog.at_level("WARNING"):
        assert tmodel.apply_liger(Other()) is False
    assert any("no patch for model type" in r.message for r in caplog.records)


def test_apply_liger_is_a_no_op_without_the_package(monkeypatch, caplog):
    monkeypatch.setattr(tmodel, "liger_available", lambda: False)
    with caplog.at_level("WARNING"):
        assert tmodel.apply_liger(_FakeModel()) is False
    assert any("not installed" in r.message for r in caplog.records)


def test_liger_available_needs_cuda(monkeypatch):
    monkeypatch.setattr(tmodel.torch.cuda, "is_available", lambda: False)
    assert tmodel.liger_available() is False


def test_liger_fused_ce_replaces_the_chunked_ce_trainer():
    class Base:
        pass

    class Chunked:
        pass

    assert trainer_class_for(chunked=True, liger=False, base=Base, chunked_cls=Chunked) is Chunked
    assert trainer_class_for(chunked=True, liger=True, base=Base, chunked_cls=Chunked) is Base
    assert trainer_class_for(chunked=False, liger=True, base=Base, chunked_cls=Chunked) is Base
    assert trainer_class_for(chunked=False, liger=False, base=Base, chunked_cls=Chunked) is Base


def test_window_normalisation_scales_a_micro_batch_mean_to_the_window():
    import torch

    from brewery_ai.train.runner import normalize_window_loss

    labels = torch.tensor([[1, 2, -100], [3, -100, -100]])  # labels[..., 1:] keeps one item
    loss = torch.tensor(2.0)
    assert normalize_window_loss(loss, labels, None).item() == 2.0
    assert normalize_window_loss(loss, labels, torch.tensor(4)).item() == 0.5
    assert normalize_window_loss(loss, labels, 4).item() == 0.5
