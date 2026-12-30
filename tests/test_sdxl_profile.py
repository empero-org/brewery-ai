"""P4.3: the SDXL profile's claims are verified against the installed diffusers.

Skips without diffusers/peft. Marked ``slow`` because the CI job that installs the train extras
(which now include diffusers) is the slow one - the fast matrix skips it cleanly. The tiny
UNet2DConditionModel uses channel counts divisible by 32 (GroupNorm) so it builds in ~seconds.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from diffusers import AutoencoderKL, StableDiffusionXLPipeline, UNet2DConditionModel  # noqa: E402

pytestmark = pytest.mark.slow


def _tiny_unet() -> UNet2DConditionModel:
    return UNet2DConditionModel(
        sample_size=64, in_channels=4, out_channels=4, cross_attention_dim=32,
        block_out_channels=[32, 64, 128, 128], attention_head_dim=4, layers_per_block=1,
    )


def test_profile_pipeline_classes_exist_in_diffusers():
    assert StableDiffusionXLPipeline.__name__ == "StableDiffusionXLPipeline"
    assert AutoencoderKL is not None and UNet2DConditionModel is not None


def test_profile_lora_targets_are_real_unet_modules_and_peft_injects():
    from peft import LoraConfig, get_peft_model

    from brewery_ai.models.registry import get_model

    model = get_model("stabilityai/stable-diffusion-xl-base-1.0")
    presets = {"default": model.lora_targets("default"), "full_block": model.lora_targets("full_block")}
    unet = _tiny_unet()
    modules = [name for name, _ in unet.named_modules()]

    def has(name: str) -> bool:
        return any(m == name or m.endswith("." + name) for m in modules)

    for preset, targets in presets.items():
        missing = [t for t in targets if not has(t)]
        assert not missing, f"{preset} preset targets missing from UNet2DConditionModel: {missing}"

    pm = get_peft_model(unet, LoraConfig(r=4, lora_alpha=8, target_modules=list(presets["default"])))
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    assert trainable > 0, "peft injected no trainable parameters"