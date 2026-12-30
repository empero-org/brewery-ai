"""SDXL training path in train/image.py: loss mechanics, tiny-UNet stepping, save format, helpers.

Skips without torch/diffusers/peft. Marked ``slow`` because the CI fast matrix lacks the train
extras. The tiny UNet2DConditionModel uses channel counts divisible by 32 (GroupNorm), like
tests/test_sdxl_profile.py, so it builds in seconds on CPU.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from diffusers import DDIMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel  # noqa: E402
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # noqa: E402

from brewery_ai.train import image as timage  # noqa: E402  # type: ignore[attr-defined]

pytestmark = pytest.mark.slow


def _tiny_unet(text_time: bool = False) -> UNet2DConditionModel:
    kwargs = dict(
        sample_size=64, in_channels=4, out_channels=4, cross_attention_dim=32,
        block_out_channels=[32, 64, 128, 128], attention_head_dim=4, layers_per_block=1,
    )
    if text_time:
        # SDXL-style size conditioning: 6 time ids * addition_time_embed_dim + the pooled text dim
        kwargs.update(
            addition_embed_type="text_time", addition_time_embed_dim=8,
            projection_class_embeddings_input_dim=6 * 8 + 32,
        )
    return UNet2DConditionModel(**kwargs)


def _scheduler() -> DDIMScheduler:
    return DDIMScheduler(num_train_timesteps=100, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False, steps_offset=1)


def _lora(unet):
    return get_peft_model(unet, LoraConfig(r=4, lora_alpha=8, target_modules=["to_q", "to_k", "to_v", "to_out.0"], init_lora_weights="gaussian"))


def test_sdxl_time_ids_normalization():
    # (1024/1000 - 1) * 2 = 0.048; the zero crop coords normalize to -2.0, like diffusers does
    assert timage.sdxl_time_ids(1024, 1024) == pytest.approx([0.048, 0.048, -2.0, -2.0, 0.048, 0.048])
    assert timage.sdxl_time_ids(512, 768)[0] == pytest.approx((512 / 1000 - 1) * 2)
    assert timage.sdxl_time_ids(512, 768)[1] == pytest.approx((768 / 1000 - 1) * 2)


def test_load_image_rgb_flattens_alpha_onto_white(tmp_path):
    from PIL import Image

    p = tmp_path / "t.png"
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(p)  # fully transparent
    t = timage.load_image_rgb(p, (32, 32))
    assert t.shape == (3, 32, 32)
    assert torch.allclose(t, torch.ones_like(t))  # transparency -> white -> +1.0


def test_sdxl_loss_finite_and_decreasing_on_tiny_unet():
    torch.manual_seed(0)
    unet = _lora(_tiny_unet())
    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3)
    sched = _scheduler()
    x0 = torch.randn(2, 4, 16, 16)
    pe = torch.randn(2, 77, 32)
    pooled = torch.randn(2, 32)
    tids = torch.randn(2, 6)
    losses = []
    for _ in range(40):
        t = torch.randint(0, 100, (2,))
        loss = timage.sdxl_loss(unet, x0, pe, pooled, tids, t, sched)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert all(math.isfinite(v) for v in losses)
    head = sum(losses[:5]) / 5
    tail = sum(losses[-5:]) / 5
    assert tail < head, f"the LoRA did not reduce the fixed-batch loss ({head} -> {tail})"


def test_sdxl_loss_text_time_unet_consumes_conditioning():
    torch.manual_seed(1)
    unet = _lora(_tiny_unet(text_time=True))
    sched = _scheduler()
    x0 = torch.randn(1, 4, 16, 16)
    pe = torch.randn(1, 77, 32)
    t = torch.randint(0, 100, (1,))
    a = float(timage.sdxl_loss(unet, x0, pe, torch.randn(1, 32), torch.randn(1, 6), t, sched).detach())
    b = float(timage.sdxl_loss(unet, x0, pe, torch.randn(1, 32), torch.randn(1, 6), t, sched).detach())
    assert math.isfinite(a) and math.isfinite(b)
    assert a != b  # different pooled/size conditioning changes the prediction: the text_time path runs
    loss = timage.sdxl_loss(unet, x0, pe, torch.zeros(1, 32), torch.zeros(1, 6), t, sched)
    loss.backward()  # gradients flow through add_embedding/add_time_proj


def test_save_lora_sdxl_writes_unet_prefixed_weights(tmp_path):
    from safetensors.torch import load_file

    unet = get_peft_model(_tiny_unet(), LoraConfig(r=4, lora_alpha=8, target_modules=["to_q"], init_lora_weights="gaussian"))
    out = tmp_path / "adapter"
    timage._save_lora(StableDiffusionXLPipeline, unet, out, get_peft_model_state_dict, "sdxl")
    names = [p.name for p in out.iterdir()]
    assert names == ["pytorch_lora_weights.safetensors"], names  # diffusers 0.43: one consolidated file
    keys = list(load_file(str(out / "pytorch_lora_weights.safetensors")).keys())
    assert keys and all(k.startswith("unet.") for k in keys), keys[:5]