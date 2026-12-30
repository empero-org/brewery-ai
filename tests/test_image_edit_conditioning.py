"""image_edit source conditioning in flow_matching_loss: the token layout, pinned with a stub DiT.

The real Qwen-Image-Edit weights cannot run on this machine (they need a ~20 GB GPU), so these
stub tests verify the plumbing instead: source tokens reach the transformer, ``img_mask`` and
``img_shapes`` extend to match, and only the target block is scored.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from brewery_ai.train import image as timage  # noqa: E402  # type: ignore[attr-defined]


class _StubPipe:
    """pack/unpack stand-ins for QwenImage21Pipeline's 2x2 latent patchify.

    pack:   (B, C, 1, h, w) -> (B, h*w//4, C*4)
    unpack: (B, seq, C*4)   -> (B, C, 1, h, w)   with h = height//16, w = width//16
    """

    @staticmethod
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        b, c, _, h, w = latents.shape
        return latents.reshape(b, c * 4, (h // 2) * (w // 2)).transpose(1, 2)

    @staticmethod
    def _unpack_latents(pred, height, width, num_channels_latents):
        b, seq, dim = pred.shape
        c = dim // 4
        h = height // 16
        w = width // 16
        return pred.transpose(1, 2).reshape(b, c, h, w).unsqueeze(2)


class _StubTransformer:
    """Emits [text | target | source]; records the kwargs the loss passed in."""

    def __init__(self, target_value: float = 0.0, source_value: float = 1e6):
        self.seen: dict = {}
        self.target_value = target_value
        self.source_value = source_value

    def __call__(self, **kwargs):
        self.seen = kwargs
        b = kwargs["hidden_states"].shape[0]
        dim = kwargs["hidden_states"].shape[2]
        text_len = kwargs["encoder_hidden_states"].shape[1]
        out = torch.full((b, text_len + kwargs["hidden_states"].shape[1], dim), self.target_value)
        if len(kwargs["img_shapes"][0]) == 2:  # source block present: paint it with the source value
            img_total = kwargs["img_mask"].shape[1] - text_len
            out[:, text_len + img_total // 2:] = self.source_value
        return (out,)


def _inputs():
    x0 = torch.randn(1, 4, 1, 8, 8)
    pe = torch.randn(1, 5, 32)
    return x0, pe, None, torch.tensor([0.5])


def test_no_source_keeps_a_single_image_block():
    stub = _StubTransformer()
    x0, pe, mask, sigmas = _inputs()
    loss = timage.flow_matching_loss(stub, _StubPipe, x0, pe, mask, sigmas)
    seen = stub.seen
    assert seen["img_shapes"] == [[(1, 8, 8)]]
    assert seen["hidden_states"].shape[1] == 16  # 8*8//4 packed image tokens
    assert seen["img_mask"].shape == (1, 5 + 16)
    assert not bool(seen["img_mask"][0, :5].any()) and bool(seen["img_mask"][0, 5:].all())
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_source_conditioning_extends_tokens_mask_and_shapes():
    stub = _StubTransformer()
    x0, pe, mask, sigmas = _inputs()
    src = torch.randn(1, 4, 1, 8, 8)
    loss = timage.flow_matching_loss(stub, _StubPipe, x0, pe, mask, sigmas, source_x0=src)
    seen = stub.seen
    assert seen["hidden_states"].shape[1] == 32  # target 16 + source 16
    assert seen["img_shapes"] == [[(1, 8, 8), (1, 8, 8)]]
    assert seen["img_mask"].shape == (1, 5 + 32)
    assert bool(seen["img_mask"][0, 5:].all())
    assert torch.isfinite(loss)


def test_only_the_target_block_is_scored():
    # the source block is painted huge: if it leaked into the prediction slice the loss would be
    # astronomically large, so a small finite loss proves the target-only scoring
    stub = _StubTransformer(target_value=0.0, source_value=1e6)
    x0, pe, mask, sigmas = _inputs()
    src = torch.randn(1, 4, 1, 8, 8)
    loss = float(timage.flow_matching_loss(stub, _StubPipe, x0, pe, mask, sigmas, source_x0=src).detach())
    # the velocity target (noise - x0) makes an O(1) loss; a source-block leak would be ~1e12
    assert math.isfinite(loss) and loss < 10.0


def test_mixed_batch_is_resampled_to_uniform():
    import random

    latents = [
        {"source_mean": "s"},
        {"source_mean": None},
        {"source_mean": "s"},
        {"source_mean": None},
    ]
    pool = [0, 1, 2, 3]
    rng = random.Random(5)
    # mixed draw with a source tie -> whole batch resampled from the source pool
    out = timage._uniform_conditional_batch([0, 1], latents, pool, rng)
    assert all(latents[i].get("source_mean") is not None for i in out)
    # full mixed draw: tie goes to the source majority
    out = timage._uniform_conditional_batch([0, 1, 2, 3], latents, pool, rng)
    assert all(latents[i].get("source_mean") is not None for i in out)
    # 1-of-3 source draw -> plain majority pool
    out = timage._uniform_conditional_batch([0, 1, 3], latents, pool, rng)
    assert all(latents[i].get("source_mean") is None for i in out)
    # uniform draws pass through unchanged
    assert timage._uniform_conditional_batch([1, 3], latents, pool, rng) == [1, 3]
    assert timage._uniform_conditional_batch([0, 2], latents, pool, rng) == [0, 2]
    # a pool without the minority kind cannot mix
    assert timage._uniform_conditional_batch([0, 0], latents, [0, 2], rng) == [0, 0]


class _EditStubTransformer:
    """Qwen-Image-Edit DiT: emits [target | source], no text tokens, no img_mask kwarg."""

    def __init__(self, target_value: float = 0.0, source_value: float = 1e6):
        self.seen: dict = {}
        self.target_value = target_value
        self.source_value = source_value

    def __call__(self, **kwargs):
        assert "img_mask" not in kwargs
        self.seen = kwargs
        b = kwargs["hidden_states"].shape[0]
        seq = kwargs["hidden_states"].shape[1]
        dim = kwargs["hidden_states"].shape[2]
        out = torch.full((b, seq, dim), self.target_value)
        if len(kwargs["img_shapes"][0]) == 2:
            out[:, seq // 2:] = self.source_value
        return (out,)


def test_qwen_image_edit_layout_uses_target_then_source_without_img_mask():
    stub = _EditStubTransformer()
    x0, pe, mask, sigmas = _inputs()
    src = torch.randn(1, 4, 1, 8, 8)
    loss = timage.flow_matching_loss(stub, _StubPipe, x0, pe, mask, sigmas, source_x0=src, kind="qwen_image_edit")
    seen = stub.seen
    assert seen["hidden_states"].shape[1] == 32  # target 16 + source 16
    assert seen["img_shapes"] == [[(1, 4, 4), (1, 4, 4)]]
    assert torch.isfinite(loss) and float(loss) < 10.0


def test_qwen_image_edit_without_source_has_one_block():
    stub = _EditStubTransformer()
    x0, pe, mask, sigmas = _inputs()
    loss = timage.flow_matching_loss(stub, _StubPipe, x0, pe, mask, sigmas, kind="qwen_image_edit")
    assert stub.seen["hidden_states"].shape[1] == 16
    assert stub.seen["img_shapes"] == [[(1, 4, 4)]]
    assert torch.isfinite(loss)