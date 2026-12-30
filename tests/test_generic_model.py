"""Generic model resolution: an unlisted Hugging Face text model gets a conservative profile."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from brewery_ai.models import generic, registry


class FakeApi:
    def __init__(self, info):
        self.info = info

    def model_info(self, model_id):
        return self.info


def _info(license="apache-2.0", gated=False, total=1_000_000_000):
    return SimpleNamespace(cardData={"license": license}, author="org", gated=gated, safetensors=SimpleNamespace(total=total))


def _config(**kw):
    base = dict(
        hidden_size=2048, num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=8,
        intermediate_size=5632, vocab_size=32000, max_position_embeddings=4096,
        tie_word_embeddings=False, auto_map=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _tok(template="<|im_start|>assistant\n"):
    return SimpleNamespace(chat_template=template, eos_token="</s>")


def test_build_generic_profile_from_hub_metadata():
    profile = generic.build_generic_profile(
        "org/foo-1b-instruct",
        api=FakeApi(_info()),
        config=_config(),
        tokenizer=_tok(),
    )
    assert profile.family.startswith("generic-") and profile.modality == "text"
    assert profile.license.id == "apache-2.0"
    v = profile.variants[0]
    assert v.id == "org/foo-1b-instruct" and v.kind == "instruct"
    assert v.params_b == 1.0 and v.layers == 24 and v.hidden == 2048 and v.context == 4096
    assert profile.chat_format["assistant_header"] == "<|im_start|>assistant\n"
    assert "q_proj" in profile.lora_targets["default"]
    assert profile.guidelines == {}  # defaults.yaml supplies the conservative bands
    assert any("Generic profile" in n for n in profile.notes)


def test_generic_license_mapping():
    for raw, expected in [("apache-2.0", "apache-2.0"), ("mit", "mit"), ("llama3.1", "llama3"), ("gemma-3", "gemma"), ("weird-license", "weird-license")]:
        profile = generic.build_generic_profile("org/m", api=FakeApi(_info(raw)), config=_config(), tokenizer=_tok())
        assert profile.license.id == expected


def test_generic_chat_format_detection():
    assert generic._detect_chat_format(_tok("<start_of_turn>model\n"))["assistant_header"] == "<start_of_turn>model\n"
    assert generic._detect_chat_format(_tok("<|assistant|>\n"))["turn_end"][:2] == ["<|end|>", "<|endoftext|>"]
    assert generic._detect_chat_format(_tok("[/INST]"))["assistant_header"] == "[/INST]"
    assert generic._detect_chat_format(_tok("<｜Assistant｜>"))["assistant_header"] == "<｜Assistant｜>"
    fallback = generic._detect_chat_format(_tok("something else"))
    assert fallback["assistant_header"] == "<|assistant|>\n"


def test_generic_requires_chat_template_and_hf_id():
    with pytest.raises(KeyError, match="chat template"):
        generic.build_generic_profile("org/m", api=FakeApi(_info()), config=_config(), tokenizer=_tok(None))
    with pytest.raises(KeyError, match="Hugging Face repo id"):
        generic.build_generic_profile("not-a-repo")


def test_resolve_model_falls_back_to_generic(monkeypatch):
    profile = generic.build_generic_profile("org/foo", api=FakeApi(_info()), config=_config(), tokenizer=_tok())
    monkeypatch.setattr(registry, "find_model", lambda model_id: None)
    monkeypatch.setattr(generic, "build_generic_profile", lambda model_id: profile)
    registry.clear_generic_cache()
    model = registry.resolve_model("org/foo")
    assert model.id == "org/foo" and model.family == profile.family
    # cached: a second call does not rebuild
    calls = []
    monkeypatch.setattr(generic, "build_generic_profile", lambda model_id: calls.append(model_id) or profile)
    assert registry.resolve_model("org/foo").id == "org/foo" and calls == []
    registry.clear_generic_cache()


def test_get_model_unknown_non_repo_id_raises():
    with pytest.raises(KeyError):
        registry.get_model("definitely-not-a-model")


def test_generic_profile_survives_a_job_snapshot():
    profile = generic.build_generic_profile("org/foo", api=FakeApi(_info()), config=_config(), tokenizer=_tok())
    model = registry._resolve(profile, profile.variants[0])
    snap = registry.snapshot(model)
    again = registry.from_snapshot(snap)
    assert again.id == model.id and again.family == model.family
    assert again.chat_format_dict()["assistant_header"] == model.chat_format_dict()["assistant_header"]
