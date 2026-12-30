"""Independent DPO loss reference and per-run reference-score recomputation."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from brewery_ai.train.dpo import dpo_loss, precompute_reference  # noqa: E402


def test_dpo_loss_matches_independent_formula():
    policy_c = torch.tensor([0.8, -0.4])
    policy_r = torch.tensor([0.1, -0.9])
    ref_c = torch.tensor([0.3, -0.2])
    ref_r = torch.tensor([-0.5, -1.1])
    beta = 0.2
    smoothing = 0.1
    loss, _, _ = dpo_loss(policy_c, policy_r, ref_c, ref_r, beta, smoothing)
    margins = beta * ((policy_c - ref_c) - (policy_r - ref_r))
    expected = torch.tensor([
        (1 - smoothing) * (-math.log(1 / (1 + math.exp(-float(m))))) + smoothing * (-math.log(1 / (1 + math.exp(float(m)))))
        for m in margins
    ]).mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6, abs=1e-6)


def test_precompute_reference_recomputes_after_weight_change(tiny_model_dir, qwen_tokenizer):
    from transformers import AutoModelForCausalLM

    from brewery_ai.etf.render import ChatFormat, Renderer
    from brewery_ai.models.registry import get_model
    from brewery_ai.train.data import PreferenceCollator, PreferenceDataset

    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32)
    fmt = ChatFormat.from_dict(get_model("Qwen/Qwen3-0.6B").chat_format_dict())
    renderer = Renderer(qwen_tokenizer, fmt, max_len=256)
    record = {
        "messages": [{"role": "user", "content": "hello"}],
        "chosen": [{"role": "assistant", "content": "good answer"}],
        "rejected": [{"role": "assistant", "content": "bad answer"}],
    }
    pair = renderer.encode_preference(record)
    assert pair is not None
    dataset = PreferenceDataset([pair])
    collator = PreferenceCollator(qwen_tokenizer.pad_token_id)
    first = precompute_reference(model, dataset, collator, 1)
    assert len(first) == 1 and all(math.isfinite(x) for x in first[0])
    with torch.no_grad():
        model.lm_head.weight.add_(0.05)
    second = precompute_reference(model, dataset, collator, 1)
    assert second != first
