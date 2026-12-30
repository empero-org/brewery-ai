"""Vision coverage: the model families named in the original Brewery README stay first-class."""

from __future__ import annotations

import pytest

from brewery_ai.models.registry import _resolve, families

# Text families promised by the original vision (plus the image family).
ORIGINAL_TEXT = ("qwen3", "qwen3_5", "qwen3_5_moe", "llama3", "gemma3", "gemma4")
ORIGINAL_IMAGE = ("qwen_image",)


def _by_family():
    return {p.family: p for p in families()}


def test_original_text_families_are_present_and_recommended():
    profiles = _by_family()
    for family in ORIGINAL_TEXT:
        assert family in profiles, f"missing original-vision family {family}"
        p = profiles[family]
        assert p.modality == "text"
        assert any(v.recommended for v in p.variants), f"{family} has no recommended variant"
        assert p.chat_format, f"{family} has no chat_format"
        assert "default" in p.lora_targets
        assert p.license.id and p.license.name


def test_original_image_family_is_present():
    profiles = _by_family()
    for family in ORIGINAL_IMAGE:
        assert family in profiles
        p = profiles[family]
        assert p.modality == "image"
        assert any(v.recommended for v in p.variants)
        assert p.pipeline.get("kind")


def test_every_shipped_profile_has_a_recommended_variant_and_licence():
    for p in families():
        assert p.license.id and p.license.name and p.license.url, p.family
        assert any(v.recommended for v in p.variants), f"{p.family} has no recommended variant"


@pytest.mark.parametrize("family", ORIGINAL_TEXT)
def test_original_text_families_allow_lora(family):
    p = _by_family()[family]
    model = _resolve(p, p.variants[0])
    assert model.guidelines.for_method("lora").allowed
    if family != "qwen3_5_moe":  # MoE QLoRA/full are intentionally disabled (fused experts / memory)
        assert model.guidelines.for_method("qlora").allowed


def test_guided_phases_remain_the_front_door():
    from brewery_ai.agent.phases import PHASES, tools_for_phase

    keys = [p.key for p in PHASES]
    assert keys[:6] == ["welcome", "goal", "compute", "model", "data", "config"]
    assert "propose_training_config" in tools_for_phase("config")
    assert "run_brew_loop" not in tools_for_phase("goal")
    assert "start_training" in tools_for_phase("train")


def test_gemma4_uses_eager_attention_for_its_audio_tower():
    # Gemma 4 E2B/E4B include an audio tower that rejects SDPA; eager works for every variant.
    assert _by_family()["gemma4"].loading.get("attn_implementation") == "eager"
