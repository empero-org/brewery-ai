"""SDXL VRAM estimation after the encoder-size fix (calibration tasks 77/78).

The estimator's 7.0B text-encoder default was a Qwen-Image assumption; with the SDXL variant's
real encoder/VAE sizes a 512px LoRA must fit a 12 GB laptop GPU (measured peak: 5.78 GB), 1024px
must stay conservatively vetoed there, and the Qwen-Image estimate must be untouched.
"""

from brewery_ai.hardware.estimate import TrainShape, autofit, estimate_memory
from brewery_ai.models.registry import find_model

SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
QWEN_IMAGE = "Qwen/Qwen-Image-2.1"


def test_sdxl_variant_carries_its_own_encoder_sizes():
    m = find_model(SDXL)
    assert m is not None and m.modality == "image"
    assert m.variant.text_encoder_params_b == 0.82  # CLIP ViT-L/14 + OpenCLIP ViT-bigG/14
    assert m.variant.vae_params_b == 0.085


def test_sdxl_512_lora_fits_12gb():
    m = find_model(SDXL)
    est = estimate_memory(m, TrainShape("lora", objective="sft", seq_len=512, micro_batch=1))
    assert est.total_gb < 11.0, est.total_gb  # measured on an RTX 5070 Ti: 5.78 GB
    fit = autofit(m, TrainShape("lora", objective="sft", seq_len=512), vram_gb=11.9, effective_batch=4)
    assert fit.ok and fit.micro_batch >= 1


def test_sdxl_1024_still_vetoed_conservatively_on_12gb():
    m = find_model(SDXL)
    fit = autofit(m, TrainShape("lora", objective="sft", seq_len=1024), vram_gb=11.9, effective_batch=4)
    assert not fit.ok
    assert any("resolution" in s for s in fit.suggestions), fit.suggestions


def test_qwen_image_estimate_unchanged():
    m = find_model(QWEN_IMAGE)
    assert m is not None
    est = estimate_memory(m, TrainShape("lora", objective="sft", seq_len=1024, micro_batch=1))
    # its 8.77B text encoder dominates the feature-caching peak: ~20 GB
    assert 18.0 < est.total_gb < 22.0, est.total_gb