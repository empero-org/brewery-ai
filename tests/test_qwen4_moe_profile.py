"""Qwen4 MoE profile + multimodal tokenizer/model loading hooks."""

from __future__ import annotations

from types import SimpleNamespace

from brewery_ai.models.registry import get_model


def test_qwen4_moe_profile_loads():
    m = get_model("Qwen/Qwen4-35B-A3B")
    assert m.family == "qwen4_moe" and m.modality == "text"
    assert m.variant.params_b == 56.8 and m.variant.active_params_b == 3.0
    assert m.profile.loading["auto_class"] == "image_text_to_text"
    assert m.profile.loading["tokenizer_subfolder"] == "tokenizer-compat"
    assert "q_proj" in m.lora_targets("default")
    assert any(v.id == "Qwen/Qwen4-35B-A3B-FP8" for v in m.profile.variants)


def test_load_tokenizer_passes_profile_subfolder(monkeypatch):
    from transformers import AutoTokenizer

    from brewery_ai.train import model as tmodel

    seen = {}

    def fake_from_pretrained(model_id, **kwargs):
        seen["id"] = model_id
        seen["kwargs"] = kwargs
        return SimpleNamespace(chat_template="x", pad_token=None, eos_token="</s>")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", fake_from_pretrained)
    info = get_model("Qwen/Qwen4-35B-A3B")
    tmodel.load_tokenizer(info)
    assert seen["kwargs"].get("subfolder") == "tokenizer-compat"


def test_load_model_uses_image_text_to_text_for_qwen4(monkeypatch):
    from transformers import AutoModelForImageTextToText

    from brewery_ai.train import model as tmodel

    seen = {}

    def fake_from_pretrained(model_id, **kwargs):
        seen["id"] = model_id
        return SimpleNamespace(config=SimpleNamespace(use_cache=True))

    monkeypatch.setattr(AutoModelForImageTextToText, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(tmodel, "_check_download_space", lambda *args, **kwargs: None)
    info = get_model("Qwen/Qwen4-35B-A3B")
    tmodel.load_model(info, "lora", "bf16")
    assert seen["id"] == "Qwen/Qwen4-35B-A3B"
